
import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

# โหลดโมเดล AI
model_name = "valentinafeve/yolos-fashionpedia"

print("กำลังโหลดโมเดล AI...")

processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForObjectDetection.from_pretrained(model_name)

print("โหลดโมเดลสำเร็จ!")

# อ่านรูปภาพจากไฟล์
image = cv2.imread("test.jpg")

if image is None:
    print("ไม่พบรูปภาพ test.jpg")
    exit()

# แปลงภาพ BGR เป็น RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# เตรียมภาพให้ AI
inputs = processor(images=image_rgb, return_tensors="pt")

# วิเคราะห์ภาพ
with torch.no_grad():
    outputs = model(**inputs)

# ตรวจจับวัตถุ
target_sizes = torch.tensor([image_rgb.shape[:2]])

results = processor.post_process_object_detection(
    outputs,
    threshold=0.7,
    target_sizes=target_sizes
)[0]

# วาดกรอบวัตถุ
for score, label, box in zip(
    results["scores"],
    results["labels"],
    results["boxes"]
):

    x1, y1, x2, y2 = map(int, box.tolist())

    class_name = model.config.id2label[label.item()]
    confidence = score.item() * 100

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    text = f"{class_name}: {confidence:.1f}%"

    cv2.putText(
        image,
        text,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# บันทึกภาพผลลัพธ์
cv2.imwrite("result.jpg", image)

print("ตรวจจับเสร็จเรียบร้อย!")
print("บันทึกภาพผลลัพธ์เป็น result.jpg")

cv2.imshow("YOLOS Fashionpedia Detection", image)

cv2.waitKey(0)
cv2.destroyAllWindows()
