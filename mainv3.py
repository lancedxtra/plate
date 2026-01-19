import cv2
import numpy as np
import argparse
import time
import json
import os
import sys
import re
import paddle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from paddleocr import PaddleOCR

# ==================== 第一部分：核心 OCR 引擎 (集成优化版) ====================

# 初始化环境
os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 初始化 PaddleOCR (适配 v2.10)
# 自动判断设备
use_gpu = paddle.is_compiled_with_cuda()
if use_gpu:
    paddle.set_device('gpu')
else:
    paddle.set_device('cpu')

print(f"初始化 OCR 引擎 (设备: {'GPU' if use_gpu else 'CPU'})...")

# 【核心修复】：已移除 show_log=False，防止 ValueError
_ocr = PaddleOCR(
    use_angle_cls=True, 
    lang="ch", 
    text_det_box_thresh=0.3,   # 降低阈值以检测孤立汉字
    text_det_unclip_ratio=2.0, # 扩大检测框
    enable_mkldnn=False        # 关闭 CPU 加速防止 crash
)

# 常量定义
CHINESE_PROVINCES = [
    "京", "津", "冀", "晋", "蒙", "辽", "吉", "黑",
    "沪", "苏", "浙", "皖", "闽", "赣", "鲁", "豫",
    "鄂", "湘", "粤", "桂", "琼", "渝", "川", "贵",
    "云", "藏", "陕", "甘", "青", "宁", "新",
    "使", "领", "学", "警", "港", "澳"
]

def get_plate_type_by_hsv(img_crop, text):
    """车牌颜色识别 (HSV + 像素统计抗干扰版)"""
    if img_crop is None or img_crop.size == 0: return "未知"
    text = str(text).upper()
    
    # 1. 优先规则判断
    if "警" in text or "应急" in text: return "白牌 (警用)"
    if "使" in text or "领" in text: return "黑牌/白牌 (使领馆)"
    if "学" in text: return "黄牌 (教练)"
    if "港" in text or "澳" in text: return "黑牌 (港澳)"
    if len(text) == 8: return "新能源绿牌"  # 8位必绿

    # 2. 图像预处理 (中心裁剪)
    h, w = img_crop.shape[:2]
    crop_h_start, crop_h_end = int(h * 0.25), int(h * 0.75)
    crop_w_start, crop_w_end = int(w * 0.1), int(w * 0.9)
    roi = img_crop[crop_h_start:crop_h_end, crop_w_start:crop_w_end]
    
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # 3. 颜色定义
    lower_blue = np.array([100, 43, 46])
    upper_blue = np.array([124, 255, 255])
    lower_yellow = np.array([11, 43, 46])
    upper_yellow = np.array([34, 255, 255])
    lower_green = np.array([35, 43, 46])
    upper_green = np.array([99, 255, 255])
    
    # 4. 像素统计
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    mask_color_area = cv2.inRange(hsv, np.array([0, 40, 40]), np.array([180, 255, 230]))
    total_valid_pixels = cv2.countNonZero(mask_color_area)
    if total_valid_pixels == 0: total_valid_pixels = 1
    
    ratio_blue = cv2.countNonZero(mask_blue) / total_valid_pixels
    ratio_yellow = cv2.countNonZero(mask_yellow) / total_valid_pixels
    ratio_green = cv2.countNonZero(mask_green) / total_valid_pixels
    
    # 5. 竞争判定
    max_score = max(ratio_blue, ratio_yellow, ratio_green)
    if max_score < 0.2:
        avg_v = np.mean(hsv[:,:,2])
        if avg_v < 50: return "黑牌"
        if avg_v > 200: return "白牌"
        if len(text) == 7: return "蓝牌"
        return "未知"
        
    if ratio_blue == max_score: return "蓝牌"
    elif ratio_yellow == max_score: return "黄牌"
    elif ratio_green == max_score: return "新能源绿牌"
    return "蓝牌"

def correct_license_plate_text(text):
    """字符纠正"""
    if not text or len(text) < 2: return text
    corrected = text.upper()
    
    # 基础替换
    replacements = {'I': '1', 'O': '0', 'Q': '0', 'U': 'V'}
    special_map = {"五水": "警", "言敬": "警", "敬": "警", "使": "使", "领": "领"}
    
    for k, v in special_map.items():
        if k in corrected: corrected = corrected.replace(k, v)
    
    # 必须汉字开头
    if corrected[0] not in CHINESE_PROVINCES:
        if corrected[0] in replacements: corrected = "京" + corrected[1:]
            
    # 第二位必须是字母
    if len(corrected) > 1:
        if corrected[1] == '0': corrected = corrected[0] + 'D' + corrected[2:] # 0->D
        elif corrected[1] in ['I', 'O']: corrected = corrected[0] + replacements.get(corrected[1], 'A') + corrected[2:]

    # 清理非法字符
    corrected = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fff]', '', corrected)
    return corrected

def validate_license_plate_format(text):
    """简单格式校验"""
    if len(text) < 7: return False
    if text[0] not in CHINESE_PROVINCES: return False
    if not text[1].isalpha(): return False
    digit_count = sum(1 for c in text if c.isdigit())
    if digit_count == 0: return False
    return True

def merge_nearby_boxes(candidates, x_threshold=50, y_threshold=20):
    """合并断开的文本框 (如 黄牌 苏-C)"""
    if not candidates: return []
    
    # 计算中心
    for item in candidates:
        box = np.array(item['box'])
        item['cx'] = np.mean(box[:, 0])
        item['cy'] = np.mean(box[:, 1])
        item['min_x'] = np.min(box[:, 0])

    # 排序: 先Y后X
    candidates.sort(key=lambda k: (int(k['cy'] / y_threshold), k['min_x']))
    
    merged = []
    current = candidates[0]
    
    for next_item in candidates[1:]:
        y_diff = abs(current['cy'] - next_item['cy'])
        curr_right = np.max(np.array(current['box'])[:, 0])
        next_left = np.min(np.array(next_item['box'])[:, 0])
        x_dist = next_left - curr_right
        
        if y_diff < y_threshold and x_dist < x_threshold:
            # 合并
            current['text'] += next_item['text']
            current['score'] = (current['score'] + next_item['score']) / 2
            # 扩展坐标
            box1, box2 = np.array(current['box']), np.array(next_item['box'])
            current['box'] = [
                [min(np.min(box1[:,0]), np.min(box2[:,0])), min(np.min(box1[:,1]), np.min(box2[:,1]))],
                [max(np.max(box1[:,0]), np.max(box2[:,0])), min(np.min(box1[:,1]), np.min(box2[:,1]))],
                [max(np.max(box1[:,0]), np.max(box2[:,0])), max(np.max(box1[:,1]), np.max(box2[:,1]))],
                [min(np.min(box1[:,0]), np.min(box2[:,0])), max(np.max(box1[:,1]), np.max(box2[:,1]))]
            ]
            current['cx'] = np.mean(np.array(current['box'])[:, 0])
            current['cy'] = np.mean(np.array(current['box'])[:, 1])
        else:
            merged.append(current)
            current = next_item
    merged.append(current)
    return merged

def get_license_plate_info(input_data: Union[str, np.ndarray]):
    """
    主识别函数 (修复 UnboundLocalError)
    """
    try:
        # 1. 统一输入为图像数组
        if isinstance(input_data, str):
            with open(input_data, 'rb') as f:
                img_bytes = f.read()
                full_img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        else:
            full_img = input_data
            
        if full_img is None: return None
        
        # 2. OCR 识别
        result = _ocr.ocr(full_img)
        if not result: return None
        
        # 3. 解析结果 (兼容不同版本)
        ocr_candidates = []
        data = result[0] if (isinstance(result, list) and len(result) > 0) else result

        # 适配 PaddleX Server 格式
        if isinstance(data, dict) and 'rec_texts' in data and isinstance(data['rec_texts'], list):
            texts = data['rec_texts']
            scores = data.get('rec_scores', [])
            boxes = data.get('dt_polys') if 'dt_polys' in data else data.get('points', [])
            for i, text in enumerate(texts):
                score = scores[i] if i < len(scores) else 0.0
                box = boxes[i] if i < len(boxes) else []
                ocr_candidates.append({'text': text, 'score': score, 'box': box})
        # 适配标准格式
        elif isinstance(data, list):
            for line in data:
                if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                    ocr_candidates.append({'text': line[1][0], 'score': line[1][1], 'box': line[0]})
        
        # 4. 合并断字
        ocr_candidates = merge_nearby_boxes(ocr_candidates)
        
        # 5. 筛选最佳结果
        plate_candidates = []
        for item in ocr_candidates:
            text = item.get('text', '')
            score = float(item.get('score', 0.0))
            box = item.get('box', [])
            
            cleaned = text.replace(" ", "").replace("·", "").replace("-", "").upper()
            if len(cleaned) < 5: continue
            
            corrected = correct_license_plate_text(cleaned)
            is_valid = validate_license_plate_format(corrected)
            
            final_score = score * 0.7 + (0.3 if is_valid else 0)
            
            plate_candidates.append({
                'text': corrected,
                'score': final_score,
                'ocr_score': score,
                'box': box,
                'is_valid': is_valid
            })
            
        if not plate_candidates: return None
        
        # 排序
        plate_candidates.sort(key=lambda x: (x['is_valid'], x['score']), reverse=True)
        best = plate_candidates[0]
        
        # 6. 颜色识别 (核心修复点)
        plate_type = "未知"  # <--- 【修复】在 try 之前初始化，防止 UnboundLocalError
        
        try:
            box_int = np.array(best['box']).astype(np.int32)
            x, y, w, h = cv2.boundingRect(box_int)
            h_img, w_img = full_img.shape[:2]
            # 增加边界保护
            y1, y2 = max(0, y), min(h_img, y+h)
            x1, x2 = max(0, x), min(w_img, x+w)
            
            if y2 > y1 and x2 > x1:
                plate_crop = full_img[y1:y2, x1:x2]
                plate_type = get_plate_type_by_hsv(plate_crop, best['text'])
        except Exception:
            # 即使发生错误，plate_type 依然是 "未知"，不会报错
            pass
            
        return best['text'], best['ocr_score'], plate_type

    except Exception as e:
        # print(f"OCR Error: {e}")
        return None

# ==================== 第二部分：兼容性层 (Fallback Class) ====================

class FallbackDetector:
    """使用 PaddleOCR 的检测功能作为备用检测器"""
    def __init__(self, **kwargs):
        print("注意: 使用 PaddleOCR 内置检测器")
        
    def detect_all_and_rectify(self, image_path: str) -> List[Dict]:
        if isinstance(image_path, str):
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), -1)
        else:
            img = image_path
        if img is None: return []

        result = _ocr.ocr(img, det=True, rec=False, cls=False)
        plates = []
        if result and result[0]:
            for box in result[0]:
                box_np = np.array(box).astype(np.int32)
                x, y, w, h = cv2.boundingRect(box_np)
                h_img, w_img = img.shape[:2]
                y1 = max(0, y - 5)
                y2 = min(h_img, y + h + 5)
                x1 = max(0, x - 5)
                x2 = min(w_img, x + w + 5)
                crop = img[y1:y2, x1:x2]
                plates.append({'bbox': (x1, y1, x2, y2), 'confidence': 0.99, 'rectified': crop})
        return plates

# 尝试导入外部模块，如果失败则使用 Mock
try:
    from license_plate_detection import LicensePlateDetector
except ImportError:
    LicensePlateDetector = FallbackDetector

try:
    from license_plate_preprocessor import LicensePlatePreprocessor
except ImportError:
    class LicensePlatePreprocessor:
        def __init__(self, target_size=None): pass
        def preprocess_with_color_recovery(self, img, detect_plate_region=True):
            return img, {}

try:
    from video_processor import VideoLicensePlateProcessor
    VIDEO_PROCESSOR_AVAILABLE = True
except ImportError:
    VIDEO_PROCESSOR_AVAILABLE = False

# ==================== 第三部分：系统主逻辑 ====================

class LicensePlateSystem:
    def __init__(self, detection_model_path='yolov8s.pt', detection_conf_threshold=0.5, use_preprocessing=True):
        print("=" * 60)
        print("初始化车牌识别系统...")
        self.detector = LicensePlateDetector(model_path=detection_model_path, conf_threshold=detection_conf_threshold)
        self.preprocessor = LicensePlatePreprocessor(target_size=(640, 480))
        self.use_preprocessing = use_preprocessing
        print("✓ 系统初始化完成")

    def process_single_plate(self, original_image, plate_info, output_dir, plate_index, save_results=True):
        rectified_image = plate_info['rectified']
        if rectified_image is None or rectified_image.size == 0: return None
        
        preprocessed_image = rectified_image
        if self.use_preprocessing:
            try:
                preprocessed_image, _ = self.preprocessor.preprocess_with_color_recovery(rectified_image)
            except:
                preprocessed_image = rectified_image
        
        ocr_start = time.time()
        # 直接调用内部定义的 get_license_plate_info，不依赖外部文件
        ocr_result = get_license_plate_info(preprocessed_image)
        ocr_time = time.time() - ocr_start
        
        plate_text, ocr_confidence, plate_type = "未知", 0.0, "未知"
        if ocr_result:
            plate_text, ocr_confidence, plate_type = ocr_result
            print(f"  识别成功: {plate_text} ({plate_type}) {ocr_confidence:.2f}")
        
        annotated_image = self._annotate_plate(original_image.copy(), plate_info['bbox'], plate_text, ocr_confidence, plate_type)
        
        result = {
            'plate_id': plate_index,
            'bbox': plate_info['bbox'],
            'detection_confidence': float(plate_info.get('confidence', 0.0)),
            'plate_text': plate_text,
            'ocr_confidence': float(ocr_confidence),
            'plate_type': plate_type,
            'ocr_time': ocr_time,
            'annotated_image': annotated_image
        }
        
        if save_results and output_dir:
            self._save_single_result(result, output_dir, plate_index, preprocessed_image)
        return result

    def process_image(self, image_path, save_results=True, output_dir="results"):
        print(f"\n处理图片: {image_path}")
        original_image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), -1)
        if original_image is None: return []
            
        plates_info = self.detector.detect_all_and_rectify(image_path)
        if not plates_info:
            print("未检测到车牌")
            return []
            
        if save_results: Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        all_results = []
        for i, info in enumerate(plates_info):
            res = self.process_single_plate(original_image, info, output_dir, i+1, save_results)
            if res: all_results.append(res)
            
        if save_results and all_results:
             cv2.imwrite(f"{output_dir}/final_result.jpg", all_results[-1]['annotated_image'])
        return all_results

    def start_camera_detection(self, camera_index=0, output_dir="camera_results", **kwargs):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("无法打开摄像头")
            return

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        print("按 'Q' 退出, 'S' 截图")
        
        frame_count = 0
        detection_interval = kwargs.get('detection_interval', 5)
        last_results = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame_count += 1
                display_frame = frame.copy()
                
                if frame_count % detection_interval == 0:
                    try:
                        plates_info = self.detector.detect_all_and_rectify(frame)
                    except:
                        tmp_path = "temp_cam.jpg"
                        cv2.imwrite(tmp_path, frame)
                        plates_info = self.detector.detect_all_and_rectify(tmp_path)

                    last_results = []
                    if plates_info:
                        for info in plates_info:
                            rectified = info.get('rectified')
                            if rectified is None: continue
                            ocr_res = get_license_plate_info(rectified)
                            if ocr_res:
                                txt, conf, typ = ocr_res
                                last_results.append({'bbox': info['bbox'], 'text': txt, 'type': typ, 'conf': conf})

                for res in last_results:
                    x1, y1, x2, y2 = res['bbox']
                    color = (0, 255, 0) if res['text'] != "未知" else (0, 0, 255)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(display_frame, f"{res['text']} {res['type']}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                cv2.imshow('Camera LPR', display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'): break
                if key == ord('s'): 
                    cv2.imwrite(f"{output_dir}/snap_{int(time.time())}.jpg", frame)
                    print("截图已保存")
        finally:
            cap.release()
            cv2.destroyAllWindows()

    def _annotate_plate(self, image, bbox, text, conf, ptype):
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0) if text != "未知" else (0, 0, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        label = f"{text} {ptype} {conf:.2f}"
        cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return image

    def _save_single_result(self, result, output_dir, pid, plate_img):
        base = f"{output_dir}/plate_{pid}"
        cv2.imwrite(f"{base}_crop.jpg", plate_img)
        with open(f"{base}_info.txt", "w", encoding="utf-8") as f:
            f.write(f"号码: {result['plate_text']}\n类型: {result['plate_type']}\n置信度: {result['ocr_confidence']}")
    
    # 简单的包装函数供 Video 模块调用
    def _process_camera_detection(self, frame, plate_info, idx):
        rectified = plate_info['rectified']
        res = get_license_plate_info(rectified)
        if res:
            return {'plate_text': res[0], 'ocr_confidence': res[1], 'plate_type': res[2], 'bbox': plate_info['bbox']}
        return {'plate_text': '未知', 'bbox': plate_info['bbox']}
    
    def _annotate_camera_frame(self, frame, result):
        if 'bbox' in result:
            self._annotate_plate(frame, result['bbox'], result.get('plate_text', ''), 0, result.get('plate_type', ''))
        return frame

# ==================== 第四部分：主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="增强版车牌识别系统")
    parser.add_argument("--image", type=str, help="图片路径")
    parser.add_argument("--camera", action="store_true", help="启动摄像头")
    parser.add_argument("--video", type=str, help="视频路径")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="检测模型")
    args = parser.parse_args()

    # 初始化系统
    system = LicensePlateSystem(detection_model_path=args.model)

    if args.image:
        system.process_image(args.image)
    elif args.camera:
        system.start_camera_detection()
    elif args.video:
        if VIDEO_PROCESSOR_AVAILABLE:
            print("正在调用视频处理器...")
            # 这里的调用逻辑视 VideoProcessor 的具体实现而定，假设使用系统默认
            processor = VideoLicensePlateProcessor.from_system(system)
            processor.process_video_file(args.video)
        else:
            print("错误：视频处理模块不可用")
    else:
        print("请指定模式: --image, --camera, 或 --video")

if __name__ == "__main__":
    main()