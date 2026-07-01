import cv2
import base64
from openai import OpenAI

client = OpenAI(api_key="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")

cap = cv2.VideoCapture(0)

ret, frame = cap.read()
cv2.imwrite("frame.jpg", frame)

with open("frame.jpg", "rb") as f:
    image_bytes = f.read()

base64_image = base64.b64encode(image_bytes).decode("utf-8")

response = client.responses.create(
    model="gpt-4.1",
    input=[{
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Identify the hand sign."},
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{base64_image}"
            }
        ]
    }]
)

print(response.output_text)