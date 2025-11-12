# ocr_horario_unico.py - VERSION 2 con detección de líneas de tabla
import os, re, csv, json, logging
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, DefaultDict
from collections import defaultdict

import numpy as np
import cv2
import imageio.v2 as imageio
from skimage import color, filters, morphology, transform

# ================== LOG ==================
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s", force=True)
logger = logging.getLogger(__name__)

# ================== CONFIG ==================
# Cambia esta ruta para procesar diferentes horarios
IMAGE_PATH = r"C:\Users\ismae\Pictures\prueba_imagenes\imagen_6_page_1.png"  # Gordillo - Test mejoras V2.1
CSV_PATH   = "resultado_ocr_unico.csv"

TIME_SLOTS = [
    ("06:20","07:10"),("07:10","08:00"),("08:00","08:50"),("08:50","09:40"),
    ("09:40","10:30"),("10:30","11:20"),("11:20","12:10"),("12:10","13:00"),
    ("13:00","13:50"),("13:50","14:40"),("14:40","15:30"),("15:30","16:20"),
    ("16:20","17:10"),("17:10","18:00"),("18:00","18:50"),("18:50","19:40"),
    ("19:40","20:30"),("20:30","21:20"),("21:20","22:10"),("22:10","23:00"),
]
DAYS_ORDER = ["Lunes","Martes","Miércoles","Jueves","Viernes","Sábado","Domingo"]

# RE auxiliares
SEMA_PAT   = re.compile(r"\b(sema\.?\s*(impar|par)|sem\.\s*(impar|par))\b", re.I)
NOISE_PAT  = re.compile(r"(Horarios en linea|Horarios en línea|aSc|ASOCIACION TECSUP|Validando|HORARIOS PFR)", re.I)
# Patrón mejorado para secciones: 1C21(I-J), 2C19(A-B), 3C23(A), 1C31S(A-B), etc.
SEC_PAT    = re.compile(r"\d+[A-Z]+\d+[A-Z]*\([A-Z](?:-[A-Z])?\)", re.I)   # Más flexible
SUBGRUPO_PAT = re.compile(r"\((?:subgrupo\s+)?([A-B])\)", re.I)  # detecta (subgrupo A) o (A)
# Patrón para detectar horas en formato HH:MM
TIME_PAT = re.compile(r"\b(\d{1,2}):(\d{2})\b")
AULA_TOKEN = re.compile(
    r"\b(?:A|B|M|F|G|V|C|D|E|VA|VS|V[A-Z])\d{1,3}\b"
    r"|A10\d\b|A11\d\b|A31\d\b|A40\d\b|A41\d\b|B10\d\b|M1\d\b"
    r"|F20\d\b|G1\d\b|TB\d?\b|C\d\b|VA[0O]?\d\b|VS[0O]?\d\b",
    re.IGNORECASE
)
COURSE_KIND = re.compile(r"\b(TEO|TAL|LAB)\b", re.I)

@dataclass
class ClassBlock:
    docente: str
    dia: str
    semana: str
    hora_inicio: str
    hora_fin: str
    curso: str
    seccion: str
    aula: str
    subgrupo: Optional[str]

# ================== UTIL ==================
def read_image_rgb(path: str) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.stack([img,img,img], axis=-1)
    if img.shape[-1] == 4:
        rgb = img[..., :3].astype(np.float32)
        a   = img[..., 3:4].astype(np.float32) / 255.0
        img = (rgb*a + 255*(1-a)).astype(np.uint8)
    return img[..., :3].astype(np.uint8)

def preprocess_image(path: str) -> np.ndarray:
    rgb = read_image_rgb(path)
    h, w = rgb.shape[:2]
    if max(h, w) < 1800:
        rgb = (transform.rescale(rgb, 1.5, channel_axis=-1, anti_aliasing=True) * 255).astype(np.uint8)
    gray = color.rgb2gray(rgb)
    thr  = filters.threshold_sauvola(gray, window_size=35, k=0.2)
    bin_img = (gray > thr).astype(np.uint8) * 255
    bin_img = morphology.opening(bin_img, morphology.square(1)).astype(np.uint8)
    return np.stack([bin_img, bin_img, bin_img], axis=-1)

# ================== DETECCIÓN DE LÍNEAS DE TABLA (V2) ==================
def detect_table_lines(image_path: str) -> Tuple[List[int], List[int]]:
    """
    Detecta líneas horizontales y verticales de la tabla usando OpenCV.
    Retorna: (columnas_x, filas_y) - posiciones de las líneas
    """
    # Leer imagen original
    img = cv2.imread(image_path)
    if img is None:
        logger.warning("No se pudo leer la imagen para detectar líneas")
        return [], []
    
    # Convertir a escala de grises
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Binarización adaptativa
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 15, 5)
    
    # Detectar líneas horizontales
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    detect_horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    h_lines = cv2.HoughLinesP(detect_horizontal, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    
    # Detectar líneas verticales
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    detect_vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    v_lines = cv2.HoughLinesP(detect_vertical, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    
    # Extraer posiciones Y de líneas horizontales (filas)
    y_positions = []
    if h_lines is not None:
        for line in h_lines:
            x1, y1, x2, y2 = line[0]
            y_positions.append((y1 + y2) // 2)
    
    # Extraer posiciones X de líneas verticales (columnas)
    x_positions = []
    if v_lines is not None:
        for line in v_lines:
            x1, y1, x2, y2 = line[0]
            x_positions.append((x1 + x2) // 2)
    
    # Agrupar líneas cercanas (dentro de 10 pixels)
    def cluster_lines(positions, threshold=10):
        if not positions:
            return []
        positions = sorted(positions)
        clusters = [[positions[0]]]
        for pos in positions[1:]:
            if pos - clusters[-1][-1] <= threshold:
                clusters[-1].append(pos)
            else:
                clusters.append([pos])
        return [int(np.mean(cluster)) for cluster in clusters]
    
    x_lines = cluster_lines(x_positions, threshold=15)
    y_lines = cluster_lines(y_positions, threshold=15)
    
    logger.info(f"Líneas detectadas: {len(x_lines)} columnas, {len(y_lines)} filas")
    
    return x_lines, y_lines

def find_cell_boundaries(x_center: float, y_center: float, 
                        x_lines: List[int], y_lines: List[int]) -> Tuple[int, int, int, int]:
    """
    Encuentra los límites de la celda que contiene el punto (x_center, y_center).
    Retorna: (x_start, x_end, y_start, y_end)
    """
    # Encontrar las líneas verticales que rodean x_center
    x_left = max([x for x in x_lines if x <= x_center], default=0)
    x_right = min([x for x in x_lines if x > x_center], default=x_left + 100)
    
    # Encontrar las líneas horizontales que rodean y_center
    y_top = max([y for y in y_lines if y <= y_center], default=0)
    y_bottom = min([y for y in y_lines if y > y_center], default=y_top + 100)
    
    return x_left, x_right, y_top, y_bottom

def map_x_position_to_timeslot(x_pos: float, x_lines: List[int], time_columns: List[int]) -> int:
    """
    Mapea una posición X de la imagen a un índice de TIME_SLOTS.
    Usa las líneas verticales detectadas para determinar la columna real.
    """
    if not x_lines or not time_columns:
        return 0
    
    # Ordenar las líneas de tiempo por posición X
    sorted_cols = sorted(time_columns)
    
    # Encontrar qué columna de tiempo está más cerca de x_pos
    min_dist = float('inf')
    best_col = 0
    
    for col in sorted_cols:
        dist = abs(col - x_pos)
        if dist < min_dist:
            min_dist = dist
            best_col = col
    
    # Convertir la posición de columna a índice de TIME_SLOTS
    # Asumiendo que las columnas están distribuidas uniformemente
    if best_col in time_columns:
        idx = time_columns.index(best_col)
        return min(idx, len(TIME_SLOTS) - 1)
    
    return 0

def box_center(box) -> Tuple[float, float]:
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return (sum(xs)/4.0, sum(ys)/4.0)

# ================== OCR ==================
def run_ocr(image_path: str):
    import easyocr
    pre = preprocess_image(image_path)
    reader = easyocr.Reader(['es','en'], gpu=False, verbose=False)
    # Parámetros optimizados para detectar texto pequeño (aulas)
    res = reader.readtext(pre, detail=1, paragraph=False, 
                          min_size=5,          # Reducir tamaño mínimo (default: 10)
                          text_threshold=0.5,  # Más permisivo (default: 0.7)
                          low_text=0.2,        # Detectar texto débil (default: 0.4)
                          link_threshold=0.2,  # Unir cajas cercanas (default: 0.4)
                          width_ths=0.3)       # Ancho mínimo reducido (default: 0.5)
    items = []
    for it in res:
        if not isinstance(it,(list,tuple)) or len(it) < 3: continue
        box, txt, conf = it[0], it[1], it[2]
        if isinstance(box,(list,tuple)) and len(box) >= 4:
            pts = [[float(p[0]), float(p[1])] for p in box[:4]]
            items.append((pts, (str(txt), float(conf))))
    logger.info(f"OCR (EasyOCR) normalizado: {len(items)} items")
    return items

# ================== HEADER / GRID ==================
def get_teacher_name(ocr_items) -> str:
    horarios_y, xmin, xmax = None, 1e9, -1e9
    for box,(txt,conf) in ocr_items:
        for x,_ in box: xmin = min(xmin, x); xmax = max(xmax, x)
        if "HORARIOS PFR" in txt.upper():
            _, horarios_y = box_center(box)
    if horarios_y is None:
        return ""
    xc = (xmin + xmax) / 2.0
    best_txt, best_score = "", (1e9, 1e9)
    for box,(txt,conf) in ocr_items:
        cx, cy = box_center(box)
        if not (horarios_y + 10 <= cy <= horarios_y + 180): continue
        if len(txt.strip()) < 5: continue
        score = (abs(cy-(horarios_y+90)), abs(cx-xc))
        if score < best_score:
            best_txt, best_score = txt.strip(), score
    if best_txt:
        logger.info(f"Docente detectado: {best_txt}")
    return best_txt

def fit_columns_linear(cols_raw):
    ns = np.array([n for n,_ in cols_raw], dtype=np.float64)
    xs = np.array([x for _,x in cols_raw], dtype=np.float64)
    A = np.vstack([np.ones_like(ns), ns]).T
    a, b = np.linalg.lstsq(A, xs, rcond=None)[0]
    return {n: float(a + b*n) for n in range(20)}

def get_time_columns(ocr_items) -> Dict[int,float]:
    header = []
    for box,(txt,conf) in ocr_items:
        t = txt.strip()
        if t.isdigit():
            n = int(t)
            if 0 <= n <= 19 and conf > 0.4:
                cx, cy = box_center(box)
                header.append((n, cx, cy))
    if not header:
        logger.warning("No se detectaron números de columnas.")
        return {}
    avg_y = sum(y for _,_,y in header) / len(header)
    base  = [(n, x) for n, x, y in header if abs(y - avg_y) < 30]
    if len(base) >= 3:
        cols = fit_columns_linear(base)
        logger.info(f"Columnas de tiempo (reconstruidas) OK; base: {sorted(n for n,_ in base)}")
    else:
        cols = {n: x for n, x in base}
        logger.info(f"Columnas de tiempo detectadas: {sorted(cols.keys())}")
    return cols

def get_column_boundaries(cols: Dict[int,float]):
    idxs = sorted(cols)
    xs   = [cols[i] for i in idxs]
    bounds = [(xs[i] + xs[i+1]) / 2.0 for i in range(len(xs)-1)]
    return bounds, idxs, xs

def get_day_week_rows(ocr_items):
    xs = [p[0] for box,_ in ocr_items for p in box]
    left_limit = min(xs) + (max(xs) - min(xs)) * 0.18

    day_pos = {d: [] for d in DAYS_ORDER}
    for box,(txt,conf) in ocr_items:
        cx, cy = box_center(box)
        if cx > left_limit: 
            continue
        t = txt.strip()
        for d in DAYS_ORDER:
            if d.lower() in t.lower():
                day_pos[d].append(cy)

    rows = {d: (sum(ys)/len(ys)) for d, ys in day_pos.items() if ys}
    if not rows:
        logger.warning("No se detectaron los días.")
        return []
    sorted_days = sorted(rows.items(), key=lambda x: x[1])
    filas = []
    for i, (day, cy) in enumerate(sorted_days):
        if i < len(sorted_days) - 1:
            next_cy = sorted_days[i+1][1]
        else:
            delta = sorted_days[i][1] - sorted_days[i-1][1] if i > 0 else 140
            next_cy = cy + max(delta, 120)
        y_top = cy + 18
        y_mid = (cy + next_cy) / 2
        impar_min, impar_max = min(y_top, y_mid - 6), max(y_top, y_mid - 6)
        par_min,   par_max   = impar_max + 6,          next_cy - 6
        filas.append((day, "Impar", impar_min, impar_max))
        filas.append((day, "Par",   par_min,   par_max))

    logger.info("Filas día/semana (aprox):")
    for f in filas:
        logger.info(f"  {f[0]} {f[1]} -> y[{int(f[2])}, {int(f[3])}]")
    return filas

def which_day_week(y: float, filas) -> Tuple[str,str]:
    for dia, semana, ymin, ymax in filas:
        if ymin <= y <= ymax:     # SIN margen
            return dia, semana
    return "", ""



# ================== PARSING ==================
def is_noise(text: str) -> bool:
    if NOISE_PAT.search(text): return True
    if SEMA_PAT.search(text):  return True
    if text.strip() in DAYS_ORDER: return True
    return False

# ================== PARSING DE BLOQUES ==================

def detectar_sub_bloques(items, time_cols):
    """
    Detecta si un bloque contiene múltiples clases separadas.
    Retorna lista de tuplas (aula_principal, items) o None si es un bloque único.
    
    ESTRATEGIA V2.1:
    - Buscar AULAS diferentes (A406 vs A411)
    - Detectar SECCIONES diferentes en mismo horario
    - Separar por estos indicadores y retornar con aula etiquetada
    """
    if len(items) < 4:  # Muy pocos items para tener múltiples clases
        return None
    
    # Extraer textos y buscar aulas
    textos = [txt.strip() for _, txt, _ in items if txt and txt.strip()]
    
    # Buscar aulas
    aulas_encontradas = []
    for txt in textos:
        m = AULA_TOKEN.search(txt)
        if m:
            aula = m.group(0)
            aulas_encontradas.append(aula)
    
    logger.info(f"DEBUG: detectar_sub_bloques - aulas encontradas: {aulas_encontradas}")
    
    # Si hay 2 o más aulas DIFERENTES, probablemente son clases separadas
    aulas_unicas = list(dict.fromkeys(aulas_encontradas))  # Preserva orden
    if len(aulas_unicas) >= 2:
        logger.info(f"DEBUG: Encontradas {len(aulas_unicas)} aulas diferentes: {aulas_unicas}")
        
        # Agrupar items por aula
        items_por_aula = {aula: [] for aula in aulas_unicas}
        items_sin_aula = []
        
        for box, txt, conf in items:
            aula_item = None
            m = AULA_TOKEN.search(txt)
            if m:
                aula_item = m.group(0)
            
            if aula_item in items_por_aula:
                items_por_aula[aula_item].append((box, txt, conf))
            else:
                # Items sin aula específica (podrían ser secciones, cursos)
                items_sin_aula.append((box, txt, conf))
        
        logger.info(f"DEBUG: Items sin aula: {len(items_sin_aula)}, por aula: {[len(v) for v in items_por_aula.values()]}")
        
        # PASO 1: Dividir items sin aula por proximidad a aulas
        if items_sin_aula:
            # Encontrar Y promedio de cada aula
            aula_y_values = {}
            for aula in aulas_unicas:
                aula_items = items_por_aula[aula]
                if aula_items:
                    aula_y_values[aula] = sum(box_center(box)[1] for box, _, _ in aula_items) / len(aula_items)
            
            # Para cada item sin aula, asignarlo a la aula más cercana en Y
            for it in items_sin_aula:
                box, _, _ = it
                y = box_center(box)[1]
                
                mejor_aula = None
                menor_distancia = float('inf')
                
                for aula, aula_y in aula_y_values.items():
                    distancia = abs(y - aula_y)
                    if distancia < menor_distancia:
                        menor_distancia = distancia
                        mejor_aula = aula
                
                # Asignar si la distancia es razonable (< 50 pixels)
                if mejor_aula and menor_distancia < 50:
                    items_por_aula[mejor_aula].append(it)
        
        logger.info(f"DEBUG: Después de asignar, por aula: {[(a, len(v)) for a, v in items_por_aula.items()]}")
        
        # PASO 2: Crear sub-bloques con aula etiquetada
        sub_bloques = []
        
        # Primero buscar todos los items de curso EN LOS ITEMS ORIGINALES
        curso_items = []
        for it in items:
            _, txt, _ = it
            if COURSE_KIND.search(txt.upper()):
                if it not in curso_items:
                    curso_items.append(it)
        
        logger.info(f"DEBUG: Cursos encontrados (global): {len(curso_items)}, textos: {[t for _,t,_ in curso_items]}")
        
        for aula, items_aula in items_por_aula.items():
            if not items_aula:
                continue
            textos_aula = [t for _, t, _ in items_aula if t and t.strip()]
            logger.info(f"DEBUG: Aula {aula} - textos: {textos_aula[:5]}")  # Primeros 5 para no saturar
            # Verificar que tenga curso
            has_curso = any(COURSE_KIND.search(t.upper()) for t in textos_aula)
            logger.info(f"DEBUG: Aula {aula} - tiene curso: {has_curso}")
            
            if has_curso:
                sub_bloques.append((aula, items_aula))  # <-- CAMBIO: tupla (aula, items)
        
        # Si NO hay sub-bloques con curso PERO hay 2+ aulas y 1+ curso
        # Duplicar el curso en cada aula
        if len(sub_bloques) == 0 and len(aulas_unicas) >= 2 and curso_items:
            logger.info(f"DEBUG: Duplicando {len(curso_items)} items de curso en {len(aulas_unicas)} aulas")
            for aula in aulas_unicas:
                items_aula = list(items_por_aula[aula])  # Copiar lista
                # Agregar cursos a cada aula
                for curso_item in curso_items:
                    if curso_item not in items_aula:
                        items_aula.append(curso_item)
                sub_bloques.append((aula, items_aula))  # <-- CAMBIO: tupla (aula, items)
        
        if len(sub_bloques) >= 2:
            logger.info(f"DEBUG: ✅ Detectados {len(sub_bloques)} sub-bloques por aulas diferentes: {aulas_unicas}")
            return sub_bloques
    
    # PLAN B: Buscar múltiples secciones
    secciones_encontradas = []
    for txt in textos:
        m = SEC_PAT.search(txt)
        if m:
            sec = m.group(0)
            secciones_encontradas.append(sec)
    
    secciones_unicas = list(set(secciones_encontradas))
    if len(secciones_unicas) >= 2:
        logger.info(f"DEBUG: Detectadas {len(secciones_unicas)} secciones diferentes: {secciones_unicas}")
        # Podría ser indicador de múltiples clases pero NO siempre
        # Por ahora solo reportamos pero no separamos
    
    return None

def buscar_aula_extendida(items_del_bloque, all_ocr_items) -> str:
    """
    Busca aulas no solo en el bloque actual, sino también en la misma fila
    a la derecha del bloque (para casos donde el aula está fuera de la celda).
    
    items_del_bloque: items OCR del bloque actual [(box, text, conf), ...]
    all_ocr_items: TODOS los items OCR de la imagen [(box, (text, conf)), ...]
    
    Retorna: texto del aula si se encuentra, sino ""
    """
    if not items_del_bloque or not all_ocr_items:
        return ""
    
    # Calcular el rango Y y el X máximo del bloque
    y_coords = []
    x_coords = []
    for box, _, _ in items_del_bloque:
        _, cy = box_center(box)
        cx, _ = box_center(box)
        y_coords.append(cy)
        x_coords.append(cx)
    
    if not y_coords:
        return ""
    
    y_min = min(y_coords)
    y_max = max(y_coords)
    y_center = (y_min + y_max) / 2
    y_tolerance = (y_max - y_min) / 2 + 30  # Margen extra
    x_max_bloque = max(x_coords)
    
    # Buscar items que están a la DERECHA del bloque y en la misma fila Y
    aulas_encontradas = []
    for box, (txt, conf) in all_ocr_items:
        cx, cy = box_center(box)
        
        # Debe estar en la misma fila Y (±tolerance)
        if abs(cy - y_center) > y_tolerance:
            continue
        
        # Debe estar a la DERECHA del bloque (mayor X)
        if cx <= x_max_bloque + 50:  # Margen de 50px
            continue
        
        # Debe ser un aula (A###, B###, F###, etc.)
        if AULA_TOKEN.search(txt):
            aulas_encontradas.append((cx, txt))
    
    # Retornar el aula más cercana (menor X)
    if aulas_encontradas:
        aulas_encontradas.sort(key=lambda x: x[0])  # Ordenar por X
        return AULA_TOKEN.search(aulas_encontradas[0][1]).group(0)
    
    return ""

def parse_block_lines(texts, cols_range, cols, items_del_bloque=None, all_ocr_items=None) -> tuple:
    """
    Retorna: (curso, seccion, aula, subgrupo, hora_inicio, hora_fin)
    
    items_del_bloque: items OCR del bloque actual para búsqueda extendida de aula
    all_ocr_items: TODOS los items OCR para búsqueda extendida de aula
    """
    lines = texts  # Alias para compatibilidad
    
    if not lines:
        return "", "", "", None, None, None
    
    # Combinar todas las líneas para análisis
    full_text = " ".join(lines)
    
    # Extraer horas si están presentes en el texto
    horas_detectadas = TIME_PAT.findall(full_text)
    hora_inicio, hora_fin = None, None
    if len(horas_detectadas) >= 2:
        # Primera hora es inicio, última es fin
        h1, m1 = horas_detectadas[0]
        h2, m2 = horas_detectadas[-1]
        hora_inicio = f"{int(h1):02d}:{int(m1):02d}"
        hora_fin = f"{int(h2):02d}:{int(m2):02d}"
    
    # Extraer sección - buscar en texto completo y en lines individuales
    seccion = ""
    m_sec = SEC_PAT.search(full_text)
    if m_sec:
        seccion = m_sec.group(0).strip()
    else:
        # Buscar en cada línea individual (puede estar separada)
        for line in lines:
            m_sec = SEC_PAT.search(line)
            if m_sec:
                seccion = m_sec.group(0).strip()
                break
        
        # Si aún no se encuentra, buscar patrones más simples como "3DI(A)", "4DI(A)"
        if not seccion:
            # Patrón alternativo para detectar variaciones
            alt_pattern = re.compile(r"\d+[A-Z]+[A-Z]*\([A-Z](?:-[A-Z])?\)", re.I)
            for line in lines:
                m_alt = alt_pattern.search(line)
                if m_alt:
                    seccion = m_alt.group(0).strip()
                    break
    
    # Detectar subgrupo - buscar letras A, B o códigos como C2, C4 con validación de contexto
    sub = None
    for i, line in enumerate(lines):
        line_clean = line.strip()
        
        # VALIDACIÓN: No tomar "A" o "B" de palabras comunes
        if line_clean in ['LAB', 'TAL', 'TEO', 'PAR', 'IMPAR']:
            continue
        
        # Si es solo una letra A, B o un código como C2, C4
        if line_clean in ['A', 'B'] or re.match(r'^[A-C]\d$', line_clean):
            # Validar contexto: debe estar cerca de sección o aula
            # Verificar líneas adyacentes
            contexto_ok = False
            if i > 0:
                prev_line = lines[i-1]
                if SEC_PAT.search(prev_line) or AULA_TOKEN.search(prev_line):
                    contexto_ok = True
            if i < len(lines) - 1:
                next_line = lines[i+1]
                if SEC_PAT.search(next_line) or AULA_TOKEN.search(next_line):
                    contexto_ok = True
            
            if contexto_ok:
                sub = line_clean
                break
        
        # También buscar en el texto completo (pero no dentro de secciones)
        if not sub and line_clean and len(line_clean) < 10:  # Líneas cortas
            # Buscar patrones como "A", "B", "C2", "C4" que no sean parte de LAB/TAL/TEO
            if 'LAB' not in line_clean.upper() and 'TAL' not in line_clean.upper() and 'TEO' not in line_clean.upper():
                match = re.search(r'\b([ABC]\d?)\b', line)
                if match:
                    candidato = match.group(1)
                    # Validar que no sea parte de una sección
                    if not seccion or candidato not in seccion:
                        sub = candidato
                        break

    curso_candidates = []
    aula_tokens = []

    for line in lines:
        s = line.strip()
        if not s:
            continue
        
        # Ignorar líneas que son solo horas
        if TIME_PAT.fullmatch(s) or re.fullmatch(r'\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}', s):
            continue
            
        # Recolectar aulas
        for m in AULA_TOKEN.finditer(s):
            aula_tokens.append(m.group(0))
        
        # Agregar como candidato a curso
        curso_candidates.append(s)

    # Escoger el mejor candidato para curso
    def curso_score(t: str):
        up = t.upper()
        # Priorizar textos con TEO/TAL/LAB
        has_kind = bool(COURSE_KIND.search(up))
        # Debe tener letras
        letters = sum(ch.isalpha() for ch in t)
        # Penalizar si es solo un número o solo la sección
        if t.strip().isdigit():
            return (-1, 0, 0)
        if t == seccion:
            return (-1, 0, 0)
        # Penalizar si es solo el aula
        if AULA_TOKEN.fullmatch(t.strip()):
            return (-1, 0, 0)
        # Penalizar si contiene hora
        if TIME_PAT.search(t):
            return (-1, 0, 0)
        return (1 if has_kind else 0, letters, -len(t))

    curso = ""
    if curso_candidates:
        sorted_candidates = sorted(curso_candidates, key=curso_score, reverse=True)
        for cand in sorted_candidates:
            if curso_score(cand)[0] > 0:  # Solo si score positivo
                curso = cand
                break
    
    # Limpiar el curso: remover sección, aulas y horas
    if curso:
        # Remover la sección
        if seccion:
            curso = curso.replace(seccion, "").strip()
        # Remover aulas
        curso = AULA_TOKEN.sub("", curso).strip()
        # Remover horas
        curso = TIME_PAT.sub("", curso).strip()
        # Limpiar espacios y guiones sueltos
        curso = re.sub(r"\s+", " ", curso).strip()
        curso = re.sub(r"^\s*-\s*|\s*-\s*$", "", curso).strip()

    # Tomar aulas - puede haber múltiples separadas por espacio o /
    aula = ""
    if aula_tokens:
        # Si hay múltiples aulas, juntarlas con /
        unique_aulas = []
        seen = set()
        for a in aula_tokens:
            if a not in seen:
                unique_aulas.append(a)
                seen.add(a)
        # Si son diferentes, juntarlas; si son iguales, solo una
        if len(unique_aulas) <= 2:
            aula = " / ".join(unique_aulas)
        else:
            # Si hay más de 2, probablemente hay ruido, tomar solo la primera
            aula = unique_aulas[0]
    
    # ========== BÚSQUEDA EXTENDIDA: Si no se encontró aula en el bloque ==========
    if not aula and items_del_bloque and all_ocr_items:
        aula_extendida = buscar_aula_extendida(items_del_bloque, all_ocr_items)
        if aula_extendida:
            aula = aula_extendida
    
    # WORKAROUND: Para cursos LAB sin aula detectada, intentar inferir
    # (problema de agrupación de celdas fusionadas)
    if not aula and "LAB" in curso:
        # Esto ahora solo aplica si realmente no hay aula
        # En los nuevos horarios debería detectarse correctamente
        pass

    return curso, seccion, aula, sub, hora_inicio, hora_fin


def grid_grouping_with_satellites(ocr_items, filas, cols, time_cols=None):
    bounds, idxs, xs = get_column_boundaries(cols)
    if not bounds:
        return {}

    def x_to_col(x):
        if x < bounds[0]:  return idxs[0]
        if x >= bounds[-1]: return idxs[-1]
        for k, mid in enumerate(bounds):
            if x < mid: return idxs[k]
        return idxs[-1]

    # helpers
    def y_span(run):
        ys = [box_center(b)[1] for b,_,_ in run["items"]]
        return (min(ys), max(ys)) if ys else (0,0)

    # Si a la derecha hay columnas con SOLO aula/subgrupo (o letra A/B),
    # las anexamos al run principal siempre que el solape vertical sea razonable.
    def extend_with_right_room(run, items_by_col):
        y0, y1 = y_span(run)
        c = run["c1"] + 1
        while c < 20 and items_by_col[c]:
            ts = [t for _, t, _ in items_by_col[c]]
            only_room = all(AULA_TOKEN.search(t) or (len(t) == 1 and t.isalpha() and t.isupper())
                            for t in ts)
            if not only_room:
                break
            ys = [box_center(b)[1] for b,_,_ in items_by_col[c]]
            ov = max(0.0, min(max(ys), y1) - max(min(ys), y0))
            rel = ov / max(1.0, (max(ys) - min(ys)))
            if rel < 0.5:
                break
            run["items"].extend(items_by_col[c])
            run["c1"] = c
            c += 1

    # 1) bucketizamos (dia, semana, col)
    from collections import defaultdict
    grid = defaultdict(list)
    for box,(txt,conf) in ocr_items:
        if conf < 0.35:
            continue
        t = txt.strip()
        if is_noise(t):
            continue
        cx, cy = box_center(box)
        dia, semana = which_day_week(cy, filas)
        if not dia:
            continue
        col = x_to_col(cx)
        grid[(dia, semana, col)].append((box, t, conf))

    result = {}
    for dia in DAYS_ORDER:
        for semana in ("Impar","Par"):
            items_by_col = [grid.get((dia, semana, c), []) for c in range(20)]

            # 2) runs por columnas contiguas **permitiendo 1 gap vacío**
            raw_runs = []
            c = 0
            while c < 20:
                if items_by_col[c]:
                    c0 = c
                    items = []
                    gap = 0
                    while c < 20:
                        if items_by_col[c]:
                            items.extend(items_by_col[c])
                            gap = 0
                        else:
                            if gap == 0 and c + 1 < 20 and items_by_col[c+1]:
                                # puente de 1 columna vacía
                                gap = 1
                            else:
                                break
                        c += 1
                    c1 = c - 1
                    items.sort(key=lambda it: (box_center(it[0])[1], box_center(it[0])[0]))
                    
                    # **NUEVO**: Detectar sub-bloques con múltiples cursos
                    sub_bloques = detectar_sub_bloques(items, time_cols or cols)
                    if sub_bloques and len(sub_bloques) > 1:
                        # Múltiples cursos detectados - crear runs separados CON AULA ETIQUETADA
                        for aula_principal, sb_items in sub_bloques:
                            raw_runs.append({"c0": c0, "c1": c1, "items": sb_items, "aula_forced": aula_principal})
                    else:
                        # Un solo curso - mantener como antes
                        raw_runs.append({"c0": c0, "c1": c1, "items": items})
                else:
                    c += 1
            if not raw_runs:
                continue

            # 3) separar primarios (con TEO/TAL/LAB) y satélites (sin curso)
            def has_course(run):
                return any(COURSE_KIND.search((t or "").upper()) for _,t,_ in run["items"])
            prim, sat = [], []
            for r in raw_runs:
                (prim if has_course(r) else sat).append(r)

            # 4) adjuntar satélites a su primario (derecha, solape >= 0.60, dx <= 2)
            for s in sat:
                s_y0, s_y1 = y_span(s); s_h = max(1.0, s_y1 - s_y0)
                best = None; best_key = (-1.0, -999.0)
                for p in prim:
                    if p["c1"] > s["c0"]:  # aseguramos s a la derecha de p
                        continue
                    p_y0, p_y1 = y_span(p); p_h = max(1.0, p_y1 - p_y0)
                    ov_abs = max(0.0, min(s_y1, p_y1) - max(s_y0, p_y0))
                    ov_rel = ov_abs / min(p_h, s_h)
                    dx_cols = s["c0"] - p["c1"]
                    if ov_rel >= 0.60 and dx_cols <= 2:
                        key = (ov_rel, -dx_cols)
                        if key > best_key:
                            best, best_key = p, key
                if best is not None:
                    best["items"].extend(s["items"])
                    best["c0"] = min(best["c0"], s["c0"])
                    best["c1"] = max(best["c1"], s["c1"])

            # 5) **EXTENSIÓN**: comer columnas de la derecha con solo aula/letra
            for r in prim:
                extend_with_right_room(r, items_by_col)

            prim.sort(key=lambda r: (r["c0"], r["c1"]))
            result.setdefault((dia, semana), []).extend(prim)

    return result



def fill_missing_pairs(result_by_day_week):
    OVERLAP_MIN_STRICT = 0.90  # más alto
    def overlap(a0,a1,b0,b1):
        w = max(0, min(a1,b1) - max(a0,b0) + 1)
        den = (a1-a0+1) + (b1-b0+1) - w
        return w/den if den>0 else 0.0

    def extract_tokens(run, pattern):
        txts = [t for _,t,_ in run["items"] if t and t.strip()]
        found = []
        for t in txts:
            for m in pattern.finditer(t):
                found.append(m.group(0))
        # únicos conservando orden
        seen=set(); out=[]
        for x in found:
            if x not in seen: seen.add(x); out.append(x)
        return out

    def has_course(run):
        txts = [t for _,t,_ in run["items"] if t and t.strip()]
        return any(COURSE_KIND.search(t.upper()) for t in txts)

    for dia in DAYS_ORDER:
        for (w_a, w_b) in (("Impar","Par"), ("Par","Impar")):
            src = result_by_day_week.get((dia, w_a), [])
            dst = result_by_day_week.get((dia, w_b), [])
            dst_missing = [r for r in dst if not has_course(r)]
            for t in list(dst_missing):
                t_aulas = set(extract_tokens(t, AULA_TOKEN))
                t_has_aula = bool(t_aulas)
                best = None; best_key = (-1.0, -999.0)
                for s in src:
                    if not has_course(s): 
                        continue
                    ov = overlap(t["c0"], t["c1"], s["c0"], s["c1"])
                    s_aulas = set(extract_tokens(s, AULA_TOKEN))
                    aula_match = bool(t_aulas & s_aulas)   # intersección
                    # criterio: mismo aula o (sin aula + solape muy alto)
                    ok = (aula_match) or (not t_has_aula and ov >= OVERLAP_MIN_STRICT)
                    if not ok: 
                        continue
                    key = (ov, -(abs(t["c0"]-s["c0"]) + abs(t["c1"]-s["c1"])))
                    if key > best_key:
                        best, best_key = s, key
                if best is not None:
                    # copia solo los items de curso del source
                    for it in best["items"]:
                        if COURSE_KIND.search((it[1] or "").upper()):
                            t["items"].append(it)


# ================== MAIN ==================
def process_single_image(image_path: str) -> List[ClassBlock]:
    if not os.path.isfile(image_path):
        logger.error(f"No existe la imagen: {image_path}")
        return []

    logger.info(f"Procesando imagen única: {image_path}")
    
    # NUEVA FUNCIONALIDAD V2: Detectar líneas de tabla
    x_lines, y_lines = detect_table_lines(image_path)
    
    ocr_items = run_ocr(image_path)
    if not ocr_items:
        logger.warning("Sin resultados OCR.")
        return []

    docente = get_teacher_name(ocr_items) or ""
    cols    = get_time_columns(ocr_items)
    filas   = get_day_week_rows(ocr_items)
    if not cols or not filas:
        logger.warning("Faltan columnas o filas; no se puede continuar.")
        return []

    grouped = grid_grouping_with_satellites(ocr_items, filas, cols, time_cols=cols)
    # Relleno "mirror" para recuperar bloques donde faltó el texto del curso
    fill_missing_pairs(grouped)
    
    # Completar semanas faltantes: si una semana tiene clases y la otra está vacía,
    # y las clases parecen ser las mismas, duplicar
    for dia in DAYS_ORDER:
        impar_blocks = grouped.get((dia, "Impar"), [])
        par_blocks = grouped.get((dia, "Par"), [])
        
        # Si una está vacía y la otra tiene contenido
        if impar_blocks and not par_blocks:
            # Verificar si deberíamos duplicar
            # Esto es común en horarios donde la misma clase se da ambas semanas
            grouped[(dia, "Par")] = [dict(r) for r in impar_blocks]
        elif par_blocks and not impar_blocks:
            grouped[(dia, "Impar")] = [dict(r) for r in par_blocks]

    # Almacenar x_lines para uso en el bucle siguiente
    detected_x_lines = x_lines
    detected_y_lines = y_lines
    time_cols = cols  # Guardar referencia a las columnas
    
    rows: List[ClassBlock] = []
    count_runs = 0
    for (dia, semana), runs in grouped.items():
        for run in runs:
            count_runs += 1
            c0, c1 = run["c0"], run["c1"]
            aula_forced = run.get("aula_forced", None)  # Obtener aula forzada si existe
            
            # ========== MEJORA V2.1: Detectar sub-bloques ==========
            # Si ya tiene aula_forced, no re-detectar (ya fue separado en fase 1)
            if not aula_forced:
                sub_bloques = detectar_sub_bloques(run["items"], time_cols)
            else:
                sub_bloques = None  # Ya procesado en fase 1
            
            if sub_bloques:
                # Procesar cada sub-bloque por separado
                logger.info(f"Sub-bloques detectados: {len(sub_bloques)} en {dia} {semana}")
                
                for i, (aula_forced, sub_items) in enumerate(sub_bloques):
                    # Procesar cada sub-bloque como una clase independiente
                    texts = []
                    for _, t, _ in sub_items:
                        if t and t.strip():
                            cleaned = NOISE_PAT.sub("", t).strip()
                            cleaned = cleaned.replace("MecdeS¾l", "MecdeSól")
                            cleaned = cleaned.replace("MecdeSél", "MecdeSól")
                            if cleaned:
                                texts.append(cleaned)
                    
                    if not any(COURSE_KIND.search(t.upper()) for t in texts):
                        continue
                    
                    curso, seccion, aula, sub, hora_inicio_detected, hora_fin_detected = parse_block_lines(
                        texts, (c0, c1), cols, sub_items, ocr_items)
                    
                    # FORZAR el aula del sub-bloque si no se detectó una
                    if not aula or aula == aula_forced:
                        aula = aula_forced
                    
                    logger.info(f"  Sub-bloque {i+1}/{len(sub_bloques)}: curso={curso}, seccion={seccion}, aula={aula} (forced: {aula_forced})")
                    
                    # Limpiar curso
                    if curso:
                        curso = curso.replace("MecdeS¾l", "MecdeSól")
                        curso = curso.replace("MecdeSél", "MecdeSól")
                        if seccion and seccion in curso:
                            curso = curso.replace(seccion, "").strip()
                        curso = re.sub(r"\s+", " ", curso).strip()
                    
                    if not curso:
                        curso = next((t for t in texts if COURSE_KIND.search(t.upper())), "")
                        if curso:
                            curso = AULA_TOKEN.sub("", curso)
                            curso = re.sub(r"\s+", " ", curso).strip()
                    
                    if curso and seccion and curso.endswith(seccion):
                        curso = curso[:-(len(seccion))].strip()
                    
                    subgrupo_texto = None
                    if sub:
                        subgrupo_texto = f"subgrupo {sub}"
                    
                    # Calcular tiempos para el sub-bloque
                    if detected_x_lines and len(detected_x_lines) >= 3 and time_cols:
                        x_positions = [box_center(box)[0] for box, _, _ in sub_items]
                        if x_positions:
                            x_min = min(x_positions)
                            x_max = max(x_positions)
                            x_left = max([x for x in detected_x_lines if x <= x_min], default=x_min)
                            x_right = min([x for x in detected_x_lines if x > x_max], default=x_max)
                            
                            cols_in_cell = []
                            for idx in sorted(time_cols.keys()):
                                col_x = time_cols[idx]
                                if x_left <= col_x <= x_right:
                                    cols_in_cell.append(idx)
                            
                            if cols_in_cell and len(cols_in_cell) >= 1:
                                c0_adjusted = cols_in_cell[0]
                                c1_adjusted = cols_in_cell[-1]
                                c0_adjusted = max(0, min(c0_adjusted, len(TIME_SLOTS) - 1))
                                c1_adjusted = max(0, min(c1_adjusted, len(TIME_SLOTS) - 1))
                                hora_inicio = TIME_SLOTS[c0_adjusted][0]
                                hora_fin = TIME_SLOTS[c1_adjusted][1]
                                logger.info(f"    -> Tiempo V2: cols {c0_adjusted}-{c1_adjusted}: {hora_inicio}-{hora_fin}")
                            else:
                                hora_inicio, hora_fin = TIME_SLOTS[c0][0], TIME_SLOTS[c1][1]
                        else:
                            hora_inicio, hora_fin = TIME_SLOTS[c0][0], TIME_SLOTS[c1][1]
                    else:
                        hora_inicio, hora_fin = TIME_SLOTS[c0][0], TIME_SLOTS[c1][1]
                    
                    rows.append(ClassBlock(docente, dia, semana, hora_inicio, hora_fin, curso, seccion, aula, subgrupo_texto))
                
                continue  # Ya procesamos los sub-bloques, saltar al siguiente run
            
            # ========== Procesamiento normal (sin sub-bloques) ==========
            # Limpiar textos pero mantener los caracteres importantes
            texts = []
            for _, t, _ in run["items"]:
                if t and t.strip():
                    # Solo remover el ruido explícito, no el contenido del curso
                    cleaned = NOISE_PAT.sub("", t).strip()
                    # Corrección de errores comunes del OCR
                    cleaned = cleaned.replace("MecdeS¾l", "MecdeSól")
                    cleaned = cleaned.replace("MecdeSél", "MecdeSól")  # otra variante
                    if cleaned:
                        texts.append(cleaned)

            if not any(COURSE_KIND.search(t.upper()) for t in texts):
                # después del "mirror", si aún no hay curso: no exportamos
                continue

            curso, seccion, aula, sub, hora_inicio_detected, hora_fin_detected = parse_block_lines(
                texts, (c0, c1), cols, run["items"], ocr_items)
            
            # Debug logging ANTES de aplicar aula_forced
            logger.info(f"Procesando bloque {dia} {semana}: textos={texts}")
            logger.info(f"  -> curso={curso}, seccion={seccion}, aula={aula}, sub={sub}")
            
            # Si hay aula_forced (de sub-bloques en fase 1), usarla
            if aula_forced:
                aula = aula_forced
                logger.info(f"  -> FORZANDO aula={aula_forced} (antes era: {aula})")
            
            # Limpiar el curso: remover números de columna residuales y secciones duplicadas
            if curso:
                # Corrección de errores comunes del OCR
                curso = curso.replace("MecdeS¾l", "MecdeSól")
                curso = curso.replace("MecdeSél", "MecdeSól")
                # Remover la sección del curso si aparece duplicada
                if seccion and seccion in curso:
                    curso = curso.replace(seccion, "").strip()
                # Limpiar espacios múltiples
                curso = re.sub(r"\s+", " ", curso).strip()
            
            if not curso:
                # último fallback
                curso = next((t for t in texts if COURSE_KIND.search(t.upper())), "")
                if curso:
                    curso = AULA_TOKEN.sub("", curso)
                    curso = re.sub(r"\s+", " ", curso).strip()

            # Si el curso termina con la sección, separarlos
            if curso and seccion and curso.endswith(seccion):
                curso = curso[:-(len(seccion))].strip()

            # Formatear subgrupo para el CSV
            subgrupo_texto = None
            if sub:
                subgrupo_texto = f"subgrupo {sub}"

            # ========== NUEVA LÓGICA V2: Usar líneas detectadas para tiempos precisos ==========
            if detected_x_lines and len(detected_x_lines) >= 3 and time_cols:
                # Calcular la posición X del bloque
                # Si es un sub-bloque (con aula_forced), excluir items de curso para evitar contaminar el rango X
                items_for_time = run["items"]
                if aula_forced:
                    # Filtrar items que NO son cursos para calcular tiempos más precisos
                    items_for_time = [it for it in run["items"] if not COURSE_KIND.search((it[1] or "").upper())]
                    if not items_for_time:  # Si todos eran cursos, usar todos
                        items_for_time = run["items"]
                
                x_positions = [box_center(box)[0] for box, _, _ in items_for_time]
                if x_positions:
                    x_min = min(x_positions)
                    x_max = max(x_positions)
                    
                    # Encontrar los límites de la celda fusionada usando las líneas detectadas
                    x_left = max([x for x in detected_x_lines if x <= x_min], default=x_min)
                    x_right = min([x for x in detected_x_lines if x > x_max], default=x_max)
                    
                    # Mapear las posiciones X a columnas de TIME_SLOTS
                    # time_cols es un dict {índice: posición_x}
                    # Encontrar qué índices de columna están dentro del rango [x_left, x_right]
                    cols_in_cell = []
                    for idx in sorted(time_cols.keys()):
                        col_x = time_cols[idx]
                        if x_left <= col_x <= x_right:
                            cols_in_cell.append(idx)
                    
                    if cols_in_cell and len(cols_in_cell) >= 1:
                        c0_adjusted = cols_in_cell[0]
                        c1_adjusted = cols_in_cell[-1]
                        
                        # Asegurarnos de que los índices estén en rango
                        c0_adjusted = max(0, min(c0_adjusted, len(TIME_SLOTS) - 1))
                        c1_adjusted = max(0, min(c1_adjusted, len(TIME_SLOTS) - 1))
                        
                        hora_inicio = TIME_SLOTS[c0_adjusted][0]
                        hora_fin = TIME_SLOTS[c1_adjusted][1]
                        
                        if aula_forced:
                            logger.info(f"  -> Tiempo V2 (sub-bloque, sin cursos en rango): cols {c0_adjusted}-{c1_adjusted} (x: {int(x_left)}-{int(x_right)}, {len(cols_in_cell)} cols): {hora_inicio}-{hora_fin}")
                        else:
                            logger.info(f"  -> Tiempo V2: cols {c0_adjusted}-{c1_adjusted} (x: {int(x_left)}-{int(x_right)}, {len(cols_in_cell)} cols): {hora_inicio}-{hora_fin}")
                    else:
                        # Fallback al método original
                        hora_inicio, hora_fin = TIME_SLOTS[c0][0], TIME_SLOTS[c1][1]
                        logger.info(f"  -> Tiempo V1 (fallback sin cols): {hora_inicio}-{hora_fin}")
                else:
                    hora_inicio, hora_fin = TIME_SLOTS[c0][0], TIME_SLOTS[c1][1]
            else:
                # Si no hay líneas detectadas, usar el método original
                hora_inicio, hora_fin = TIME_SLOTS[c0][0], TIME_SLOTS[c1][1]
                logger.info(f"  -> Tiempo V1 (sin líneas): {hora_inicio}-{hora_fin}")
            
            rows.append(ClassBlock(docente, dia, semana, hora_inicio, hora_fin, curso, seccion, aula, subgrupo_texto))

    logger.info(f"Bloques (runs brutos) detectados: {count_runs}")
    logger.info(f"Bloques válidos exportados: {len(rows)}")
    return rows

def export_csv(rows: List[ClassBlock], csv_path: str):
    if not rows:
        logger.warning("Nada que exportar.")
        return
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["docente","dia","semana","hora_inicio","hora_fin","curso","seccion","aula","subgrupo"])
        for r in rows:
            w.writerow([r.docente,r.dia,r.semana,r.hora_inicio,r.hora_fin,r.curso,r.seccion,r.aula,r.subgrupo])
    logger.info(f"CSV exportado en: {os.path.abspath(csv_path)}")

def export_json_data(rows: List[ClassBlock], json_path: str):
    """Exporta los datos del horario en formato JSON estructurado"""
    if not rows:
        logger.warning("Nada que exportar.")
        return
    
    data = {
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
        data["clases"].append(clase)
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"JSON (datos) exportado en: {os.path.abspath(json_path)}")

def export_json_calendar_format(rows: List[ClassBlock], json_path: str):
    """Exporta en formato de nomenclatura de calendario como LAB[701][5C24 D-Mie]-J.LEON-Programación en Móviles"""
    if not rows:
        logger.warning("Nada que exportar.")
        return
    
    # Mapeo de días completos a abreviatura
    dia_map = {
        "Lunes": "Lun",
        "Martes": "Mar",
        "Miércoles": "Mie",
        "Miercoles": "Mie",
        "Jueves": "Jue",
        "Viernes": "Vie",
        "Sábado": "Sab",
        "Sabado": "Sab",
        "Domingo": "Dom"
    }
    
    # Extraer iniciales del docente (primeras letras de apellidos)
    docente_completo = rows[0].docente if rows else ""
    partes = docente_completo.split()
    if len(partes) >= 2:
        # Primera letra del primer nombre + apellido completo
        iniciales = f"{partes[0][0]}.{partes[1].upper()}"
    else:
        iniciales = docente_completo[:10].upper()
    
    eventos = []
    
    for r in rows:
        # Extraer tipo de curso (TEO, TAL, LAB)
        tipo_curso = ""
        for tipo in ["LAB", "TAL", "TEO"]:
            if tipo in r.curso.upper():
                tipo_curso = tipo
                break
        if not tipo_curso:
            tipo_curso = "CLASE"
        
        # Extraer nombre corto del curso (sin el tipo)
        nombre_curso = r.curso
        for tipo in [".LAB", ".TAL", ".TEO", " LAB", " TAL", " TEO"]:
            nombre_curso = nombre_curso.replace(tipo, "")
        nombre_curso = nombre_curso.strip()
        
        # Abreviatura del día
        dia_abrev = dia_map.get(r.dia, r.dia[:3])
        
        # Letra de semana (I=Impar, P=Par) - solo si NO hay sección
        semana_letra = "I" if r.semana == "Impar" else "P"
        
        # Construir nomenclatura: TIPO[AULA][SECCION DIA]-INICIALES-CURSO
        aula_str = r.aula if r.aula else "---"
        
        # Si hay sección, usar SECCION + DIA (sin semana P/I)
        # Si NO hay sección, usar SEMANA-DIA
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
            "docente_iniciales": iniciales,
            "docente_completo": docente_completo,
            "curso": nombre_curso,
            "curso_completo": r.curso,
            "subgrupo": r.subgrupo
        }
        eventos.append(evento)
    
    data = {
        "docente": docente_completo,
        "docente_iniciales": iniciales,
        "total_eventos": len(eventos),
        "eventos": eventos
    }
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"JSON (calendario) exportado en: {os.path.abspath(json_path)}")

def print_readable_format(rows: List[ClassBlock]):
    """Imprime los resultados en formato legible similar al esperado por el usuario"""
    print("\n" + "="*60)
    print("RESULTADOS DEL HORARIO")
    print("="*60 + "\n")
    
    for r in rows:
        seccion_text = f"({r.seccion})" if r.seccion else ""
        subgrupo_text = f" ({r.subgrupo})" if r.subgrupo else ""
        
        print(f"{r.dia} - Semana {r.semana}")
        print(f"Curso: {r.curso} . Seccion: {r.seccion}{subgrupo_text} . Aula: {r.aula} . Hora aprox: {r.hora_inicio}-{r.hora_fin}")
        print()

if __name__ == "__main__":
    rows = process_single_image(IMAGE_PATH)
    
    # Exportar en múltiples formatos
    export_csv(rows, CSV_PATH)
    
    # JSON con datos estructurados
    json_data_path = CSV_PATH.replace(".csv", "_data.json")
    export_json_data(rows, json_data_path)
    
    # JSON con nomenclatura de calendario
    json_calendar_path = CSV_PATH.replace(".csv", "_calendar.json")
    export_json_calendar_format(rows, json_calendar_path)
    
    print_readable_format(rows)
