import numpy as np 
import tkinter as tk
from PIL import Image, ImageDraw

def relu(x):
    return np.maximum(0.0, x)

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)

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
    bbox = pil_image.getbbox()
    if bbox is None:
        return np.zeros((1, 784), dtype=np.float32)
    
    cropped = pil_image.crop(bbox)
    
    w, h = cropped.size
    if w > h:
        new_w = 20
        new_h = max(1, int(20 * h / w))
    else:
        new_h = 20
        new_w = max(1, int(20 * w / h))
        
    resized = cropped.resize((new_w, new_h), Image.LANCZOS)
    mnist_frame = Image.new("L", (28, 28), color=0)
    
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    mnist_frame.paste(resized, (paste_x, paste_y))
    
    return np.array(mnist_frame, dtype=np.float32).reshape(1, 784) / 255.0

def predict_all(pil_image):
    flat = preprocess(pil_image)
    try:
        W1, B1, W2, B2 = load_weights()
    except FileNotFoundError:
        # Fallback if model.npz is missing so UI doesn't crash during presentation
        return np.ones(10) / 10.0
    probs = forward(flat, W1, B1, W2, B2)[0]
    return probs

# --- UI event handlers ---

def make_paint_handler(canvas, draw_ctx, update_bars_fn):
    def paint(event):
        r = 14 # Slightly thicker brush makes drawing feel smoother at 400x400
        x, y = event.x, event.y
        canvas.create_oval(x-r, y-r, x+r, y+r, fill="#ffffff", outline="#ffffff")
        draw_ctx["draw"].ellipse([x-r, y-r, x+r, y+r], fill=255)
        # Dynamic live updates as you draw!
        update_bars_fn()
    return paint

def make_clear_handler(canvas, draw_ctx, result_label, reset_bars_fn):
    def clear():
        canvas.delete("all")
        draw_ctx["draw"].rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)
        result_label.config(text="Zeichne eine Zahl...")
        reset_bars_fn()
    return clear

# --- App setup ---

def build_ui():
    root = tk.Tk()
    root.title("Neuronales Netzwerk - MNIST Live Demo")
    root.configure(bg="#1e1e2e") # Modern dark background
    root.resizable(False, False)

    # Title Banner
    title_label = tk.Label(root, text="", 
                           font=("Helvetica", 18, "bold"), bg="#1e1e2e", fg="#cdd6f4")
    title_label.pack(pady=15)

    # Main content container (Canvas left, Bars right)
    main_frame = tk.Frame(root, bg="#1e1e2e")
    main_frame.pack(padx=20, pady=10)

    # Left Frame (Drawing Interface)
    left_frame = tk.Frame(main_frame, bg="#1e1e2e")
    left_frame.pack(side=tk.LEFT, padx=10)

    canvas = tk.Canvas(left_frame, width=CANVAS_SIZE, height=CANVAS_SIZE, 
                       bg="#000000", cursor="cross", highlightthickness=2, highlightbackground="#313244")
    canvas.pack()

    image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
    draw_ctx = {"image": image, "draw": ImageDraw.Draw(image)}

    # Right Frame (Probability Dashboard)
    right_frame = tk.Frame(main_frame, bg="#181825", bd=2, relief=tk.SOLID, highlightthickness=0)
    right_frame.pack(side=tk.RIGHT, padx=10, fill=tk.Y)
    
    panel_title = tk.Label(right_frame, text="Netzwerk Wahrscheinlichkeiten", 
                           font=("Helvetica", 11, "bold"), bg="#181825", fg="#a6adc8")
    panel_title.pack(pady=10, padx=15)

    # Construct the visual bar rows
    bar_widgets = []
    MAX_BAR_WIDTH = 140

    for digit in range(10):
        row = tk.Frame(right_frame, bg="#181825")
        row.pack(fill=tk.X, padx=15, pady=2)
        
        # Digit label (e.g. "0:")
        lbl = tk.Label(row, text=f"{digit}:", font=("Courier", 12, "bold"), bg="#181825", fg="#cdd6f4", width=3, anchor="w")
        lbl.pack(side=tk.LEFT)
        
        # Background container for custom progress bar
        bar_bg = tk.Frame(row, width=MAX_BAR_WIDTH, height=16, bg="#313244")
        bar_bg.pack(side=tk.LEFT, padx=5)
        bar_bg.pack_propagate(False)
        
        # The colored fill frame that stretches with confidence
        bar_fill = tk.Frame(bar_bg, width=0, height=16, bg="#89b4fa")
        bar_fill.pack(side=tk.LEFT)
        
        # Percentage text string
        pct_lbl = tk.Label(row, text="0.0%", font=("Courier", 10), bg="#181825", fg="#a6adc8", width=6, anchor="e")
        pct_lbl.pack(side=tk.LEFT)
        
        bar_widgets.append({"fill": bar_fill, "pct": pct_lbl})

    # Live update mechanism hooked into canvas motion
    def update_probabilities():
        probs = predict_all(draw_ctx["image"])
        max_idx = np.argmax(probs)
        
        for idx, p in enumerate(probs):
            calculated_width = int(p * MAX_BAR_WIDTH)
            bar_widgets[idx]["fill"].config(width=calculated_width)
            bar_widgets[idx]["pct"].config(text=f"{p*100:.1f}%")
            
            # Highlight the current winning guess in green, others in standard blue
            if idx == max_idx and p > 0.05:
                bar_widgets[idx]["fill"].config(bg="#a6e3a1")
                bar_widgets[idx]["pct"].config(fg="#a6e3a1")
            else:
                bar_widgets[idx]["fill"].config(bg="#89b4fa")
                bar_widgets[idx]["pct"].config(fg="#a6adc8")
        
        # Main overlay text update
        confidence = probs[max_idx] * 100
        result_label.config(text=f"Vorhersage: {max_idx} ({confidence:.1f}%)")

    def reset_bars():
        for widget in bar_widgets:
            widget["fill"].config(width=0, bg="#89b4fa")
            widget["pct"].config(text="0.0%", fg="#a6adc8")

    # Bottom control panel
    bottom_frame = tk.Frame(root, bg="#1e1e2e")
    bottom_frame.pack(fill=tk.X, pady=15)

    result_label = tk.Label(bottom_frame, text="Zeichne eine Ziffer...", 
                            font=("Helvetica", 14, "bold"), bg="#1e1e2e", fg="#f5e0dc")
    result_label.pack(pady=5)

    btn_frame = tk.Frame(bottom_frame, bg="#1e1e2e")
    btn_frame.pack()

    # Clear button action linking resetting canvas and right sidebar
    clear_cmd = make_clear_handler(canvas, draw_ctx, result_label, reset_bars)
    
    tk.Button(btn_frame, text="Löschen", command=clear_cmd, 
              font=("Helvetica", 11, "bold"), bg="#f38ba8", fg="#11111b", 
              activebackground="#eba0ac", relief=tk.FLAT, padx=15, pady=4).pack(side=tk.LEFT, padx=10)

    # Bind motion handlers for instant evaluation
    canvas.bind("<B1-Motion>", make_paint_handler(canvas, draw_ctx, update_probabilities))

    return root

if __name__ == "__main__":
    build_ui().mainloop()