from ultralytics import YOLO

DATA = r"C:\Yolo\CarClean\data.yaml"

# более лёгкая модель
model = YOLO("yolo11m.pt")

model.train(
    data=DATA,
    imgsz=512,     # ↓ размер
    batch=2,       # ↓ батч
    epochs=50,     # временно поменьше
    workers=0,     # Windows-safe
    device=0,      # или "cpu", если нет GPU/мало VRAM
    cache=False,   # не загружать всё в RAM
    amp=True,      # смешанная точность (экономит VRAM)
    # pin_memory=False,  # можно добавить, если всё ещё падает
)


