from ultralytics import YOLO

def convert_pt_to_onnx(pt_model_path):
    """Конвертация PT в ONNX для OpenCV"""
    try:
        model = YOLO(pt_model_path)
        
        export_path = model.export(
            format='onnx',
            imgsz=640,
            opset=11,
            simplify=True,
            dynamic=False,
            half=False
        )
        
        print(f"Успешно конвертировано: {export_path}")
        return export_path
        
    except Exception as e:
        print(f"Ошибка конвертации: {e}")
        return None

if __name__ == "__main__":
    # Укажите путь к вашей PT модели
    pt_path = '/home/aurun/Firmware2/src/aerobot_qr_search/yolo12n.pt'
    
    convert_pt_to_onnx(pt_path)