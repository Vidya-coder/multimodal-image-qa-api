from PIL import Image, ImageDraw, ImageFont

img = Image.new("RGB", (700, 350), "white")
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype("DejaVuSans.ttf", 24)
except:
    font = ImageFont.load_default()

draw.text((20, 20), "Monthly Sales", fill="black", font=font)

rows = [
    ("Jan", "120"),
    ("Feb", "150"),
    ("Mar", "180"),
    ("Apr", "200"),
]

y = 80
for month, value in rows:
    draw.text((40, y), month, fill="black", font=font)
    draw.text((200, y), value, fill="black", font=font)
    y += 50

img.save("test_chart.png")

print("Created test_chart.png")
