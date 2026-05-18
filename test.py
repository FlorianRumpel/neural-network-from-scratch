import numpy as np 
import tkinter as tk
from PIL import Image, ImageDraw

def relu(x):
	return np.maximum(0.0, x)

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1,keepdims=True))
    return e_x / e_x.sum(axis=1,keepdims=True) # only difference

CANVAS_SIZE = 400

# --- Network functions ---


def forward(flat, W1, B1, W2, B2):
    A1 = relu(flat @ W1 + B1)
    A2 = softmax(A1 @ W2 + B2)
    return A2

def load_weights(path="model.npz"):
    data = np.load(path)
    return data["W1"], data["B1"], data["W2"], data["B2"]

def preprocess(pil_image):
    # 1. Find the bounding box of your drawing (ignores the pure black background)
    bbox = pil_image.getbbox()
    if bbox is None:
        # If the canvas is completely blank, return an empty array
        return np.zeros((1, 784), dtype=np.float32)
    
    # 2. Crop tightly around the drawn digit
    cropped = pil_image.crop(bbox)
    
    # 3. Scale the digit so its largest dimension fits into a 20x20 box
    w, h = cropped.size
    if w > h:
        new_w = 20
        new_h = max(1, int(20 * h / w))
    else:
        new_h = 20
        new_w = max(1, int(20 * w / h))
        
    resized = cropped.resize((new_w, new_h), Image.LANCZOS)
    
    # 4. Create a clean 28x28 black canvas
    mnist_frame = Image.new("L", (28, 28), color=0)
    
    # 5. Paste the 20x20 digit directly into the center of the 28x28 frame
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    mnist_frame.paste(resized, (paste_x, paste_y))
    
    # 6. Flatten and normalize (matches training script)
    return np.array(mnist_frame, dtype=np.float32).reshape(1, 784) / 255.0
def predict(pil_image):
    flat         = preprocess(pil_image)
    W1, B1, W2, B2 = load_weights()
    probs        = forward(flat, W1, B1, W2, B2)
    digit        = np.argmax(probs)
    confidence   = probs[0][digit] * 100
    return digit, confidence

# --- UI event handlers ---

def make_paint_handler(canvas, draw_ctx):
    def paint(event):
        r = 12
        x, y = event.x, event.y
        canvas.create_oval(x-r, y-r, x+r, y+r, fill="white", outline="white")
        draw_ctx["draw"].ellipse([x-r, y-r, x+r, y+r], fill=255)
    return paint

def make_clear_handler(canvas, draw_ctx, label):
    def clear():
        canvas.delete("all")
        draw_ctx["draw"].rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)
        label.config(text="Male eine Zahl")
    return clear

def make_predict_handler(draw_ctx, label):
    def on_predict():
        digit, confidence = predict(draw_ctx["image"])
        label.config(text=f"Prediction: {digit}   ({confidence:.1f}% confident)")
    return on_predict

# --- App setup ---

def build_ui():
    root    = tk.Tk()
    root.title("Draw a digit")

    canvas  = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black", cursor="cross")
    canvas.pack()

    image   = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
    draw_ctx = {
        "image": image,
        "draw":  ImageDraw.Draw(image)
    }

    btn_frame = tk.Frame(root)
    btn_frame.pack()

    label = tk.Label(root, text="Male eine Zahl", font=("Helvetica", 14))
    label.pack(pady=5)

    canvas.bind("<B1-Motion>",      make_paint_handler(canvas, draw_ctx))
    canvas.bind("<ButtonRelease-1>", lambda e: None)

    tk.Button(btn_frame, text="Vorhersagen", command=make_predict_handler(draw_ctx, label)).pack(side=tk.LEFT, padx=5, pady=5)
    tk.Button(btn_frame, text="Löschen",   command=make_clear_handler(canvas, draw_ctx, label)).pack(side=tk.LEFT, padx=5, pady=5)

    return root

if __name__ == "__main__":
    build_ui().mainloop()