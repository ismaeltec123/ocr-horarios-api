from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import tempfile
import logging
from ocr_test import process_single_image, export_json_data, export_json_calendar_format
import json

app = Flask(__name__)
CORS(app)  # Permitir CORS para requests desde otros dominios

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.route('/health', methods=['GET'])
def health():
    """Endpoint para verificar que el servicio está activo"""
    return jsonify({
        'status': 'healthy',
        'message': 'OCR Horarios API está funcionando'
    }), 200

@app.route('/process-image', methods=['POST'])
def process_image():
    """
    Endpoint principal para procesar imágenes de horarios
    Recibe: imagen (multipart/form-data)
    Retorna: JSON con datos del horario y nomenclatura de calendario
    """
    try:
        # Verificar que se envió una imagen
        if 'image' not in request.files:
            return jsonify({
                'error': 'No se envió ninguna imagen',
                'message': 'Debe enviar un archivo con el nombre "image"'
            }), 400
        
        image_file = request.files['image']
        
        # Verificar que el archivo no esté vacío
        if image_file.filename == '':
            return jsonify({
                'error': 'Archivo vacío',
                'message': 'El archivo enviado está vacío'
            }), 400
        
        # Guardar temporalmente la imagen
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as temp_file:
            image_path = temp_file.name
            image_file.save(image_path)
        
        logger.info(f"Procesando imagen: {image_file.filename}")
        
        # Procesar la imagen
        rows = process_single_image(image_path)
        
        # Limpiar archivo temporal
        os.remove(image_path)
        
        if not rows:
            return jsonify({
                'error': 'No se detectaron clases',
                'message': 'No se pudo extraer información de la imagen'
            }), 422
        
        # Generar datos estructurados
        data_estructurada = {
            "docente": rows[0].docente if rows else "",
            "total_clases": len(rows),
            "clases": []
        }
        
        for r in rows:
            clase = {
                "dia": r.dia,
                "semana": r.semana,
                "hora_inicio": r.hora_inicio,
                "hora_fin": r.hora_fin,
                "curso": r.curso,
                "seccion": r.seccion,
                "aula": r.aula,
                "subgrupo": r.subgrupo
            }
            data_estructurada["clases"].append(clase)
        
        # Generar nomenclatura de calendario
        dia_map = {
            "Lunes": "Lun", "Martes": "Mar", "Miércoles": "Mie",
            "Miercoles": "Mie", "Jueves": "Jue", "Viernes": "Vie",
            "Sábado": "Sab", "Sabado": "Sab", "Domingo": "Dom"
        }
        
        docente_completo = rows[0].docente if rows else ""
        partes = docente_completo.split()
        if len(partes) >= 2:
            iniciales = f"{partes[0][0]}.{partes[1].upper()}"
        else:
            iniciales = docente_completo[:10].upper()
        
        eventos_calendario = []
        for r in rows:
            tipo_curso = ""
            for tipo in ["LAB", "TAL", "TEO"]:
                if tipo in r.curso.upper():
                    tipo_curso = tipo
                    break
            if not tipo_curso:
                tipo_curso = "CLASE"
            
            nombre_curso = r.curso
            for tipo in [".LAB", ".TAL", ".TEO", " LAB", " TAL", " TEO"]:
                nombre_curso = nombre_curso.replace(tipo, "")
            nombre_curso = nombre_curso.strip()
            
            dia_abrev = dia_map.get(r.dia, r.dia[:3])
            semana_letra = "I" if r.semana == "Impar" else "P"
            aula_str = r.aula if r.aula else "---"
            
            if r.seccion and r.seccion.strip():
                seccion_str = f"{r.seccion} {dia_abrev}"
            else:
                seccion_str = f"{semana_letra}-{dia_abrev}"
            
            nomenclatura = f"{tipo_curso}[{aula_str}][{seccion_str}]-{iniciales}-{nombre_curso}"
            
            evento = {
                "nomenclatura": nomenclatura,
                "tipo": tipo_curso,
                "aula": aula_str,
                "seccion": r.seccion,
                "semana": r.semana,
                "dia": r.dia,
                "dia_abrev": dia_abrev,
                "hora_inicio": r.hora_inicio,
                "hora_fin": r.hora_fin,
                "curso": nombre_curso
            }
            eventos_calendario.append(evento)
        
        # Respuesta completa
        response = {
            "success": True,
            "data": data_estructurada,
            "calendar": {
                "docente": docente_completo,
                "docente_iniciales": iniciales,
                "total_eventos": len(eventos_calendario),
                "eventos": eventos_calendario
            }
        }
        
        logger.info(f"Procesado exitosamente: {len(rows)} clases detectadas")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Error procesando imagen: {str(e)}")
        return jsonify({
            'error': 'Error interno del servidor',
            'message': str(e)
        }), 500

@app.route('/process-image/data', methods=['POST'])
def process_image_data_only():
    """
    Endpoint para obtener solo los datos estructurados
    Retorna: JSON con datos del horario (sin nomenclatura)
    """
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No se envió ninguna imagen'}), 400
        
        image_file = request.files['image']
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as temp_file:
            image_path = temp_file.name
            image_file.save(image_path)
        
        rows = process_single_image(image_path)
        os.remove(image_path)
        
        if not rows:
            return jsonify({'error': 'No se detectaron clases'}), 422
        
        data = {
            "docente": rows[0].docente if rows else "",
            "total_clases": len(rows),
            "clases": [
                {
                    "dia": r.dia,
                    "semana": r.semana,
                    "hora_inicio": r.hora_inicio,
                    "hora_fin": r.hora_fin,
                    "curso": r.curso,
                    "seccion": r.seccion,
                    "aula": r.aula,
                    "subgrupo": r.subgrupo
                }
                for r in rows
            ]
        }
        
        return jsonify(data), 200
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/process-image/calendar', methods=['POST'])
def process_image_calendar_only():
    """
    Endpoint para obtener solo la nomenclatura de calendario
    Retorna: JSON con nomenclatura de calendario
    """
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No se envió ninguna imagen'}), 400
        
        image_file = request.files['image']
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as temp_file:
            image_path = temp_file.name
            image_file.save(image_path)
        
        rows = process_single_image(image_path)
        os.remove(image_path)
        
        if not rows:
            return jsonify({'error': 'No se detectaron clases'}), 422
        
        # Generar archivo JSON temporal y leerlo
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json', encoding='utf-8') as temp_json:
            json_path = temp_json.name
        
        export_json_calendar_format(rows, json_path)
        
        with open(json_path, 'r', encoding='utf-8') as f:
            calendar_data = json.load(f)
        
        os.remove(json_path)
        
        return jsonify(calendar_data), 200
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
