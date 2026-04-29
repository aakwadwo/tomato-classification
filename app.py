import tkinter as tk
from tkinter import filedialog
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image, ImageTk
import numpy as np
import threading

MODEL_PATH  = "tomato_classifier.keras"
IMG_SIZE    = (224, 224)
CLASS_NAMES = {0: "Ripe", 1: "Unripe"}
COLORS      = {0: "#27ae60", 1: "#e74c3c"}

model = None

def is_likely_tomato(img_path):
    """
    Lightweight check: tomatoes are predominantly red or green.
    If the image has very little red and green, it's probably not a tomato.
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize((64, 64))  # small for speed
    arr = np.array(img).astype(float)

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    # A pixel is "tomato-like" if:
    # - red dominant (ripe): R > 120 and R > G+40 and R > B+40
    # - green dominant (unripe): G > 80 and G > R and G > B
    red_pixels   = np.sum((r > 120) & (r > g + 40) & (r > b + 40))
    green_pixels = np.sum((g > 80) & (g > r) & (g > b))
    total_pixels = 64 * 64

    tomato_ratio = (red_pixels + green_pixels) / total_pixels
    return tomato_ratio > 0.08  # at least 8% of image is tomato-coloured


class TomatoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Tomato Ripeness Classifier")
        self.root.geometry("520x680")
        self.root.resizable(False, False)
        self.root.configure(bg="#0f0f0f")
        self._build_ui()
        threading.Thread(target=self._load_model_bg, daemon=True).start()

    def _load_model_bg(self):
        global model
        self.status_var.set("Loading model...")
        model = tf.keras.models.load_model(MODEL_PATH)
        self.status_var.set("Model ready. Upload a tomato image.")

    def _build_ui(self):
        tk.Label(self.root, text="🍅 Tomato Classifier",
            bg="#0f0f0f", fg="#ffffff",
            font=("Georgia", 22, "bold")).pack(pady=(30, 4))

        tk.Label(self.root, text="Ripe or Unripe — instantly",
            bg="#0f0f0f", fg="#666666",
            font=("Georgia", 11, "italic")).pack(pady=(0, 24))

        self.img_frame = tk.Frame(self.root, bg="#1a1a1a",
            width=360, height=320,
            highlightbackground="#333333", highlightthickness=1)
        self.img_frame.pack(pady=(0, 20))
        self.img_frame.pack_propagate(False)

        self.img_label = tk.Label(self.img_frame,
            text="Click 'Upload Image'\nto get started",
            bg="#1a1a1a", fg="#444444", font=("Georgia", 12))
        self.img_label.place(relx=0.5, rely=0.5, anchor="center")

        self.upload_btn = tk.Button(self.root, text="Upload Image",
            command=self._upload_image,
            bg="#ffffff", fg="#0f0f0f",
            font=("Georgia", 12, "bold"),
            relief="flat", cursor="hand2",
            padx=32, pady=10)
        self.upload_btn.pack(pady=(0, 20))

        self.result_frame = tk.Frame(self.root, bg="#1a1a1a",
            width=360, height=110,
            highlightbackground="#333333", highlightthickness=1)
        self.result_frame.pack(pady=(0, 16))
        self.result_frame.pack_propagate(False)

        self.result_label = tk.Label(self.result_frame, text="—",
            bg="#1a1a1a", fg="#333333", font=("Georgia", 28, "bold"))
        self.result_label.place(relx=0.5, rely=0.38, anchor="center")

        self.confidence_label = tk.Label(self.result_frame, text="",
            bg="#1a1a1a", fg="#555555", font=("Georgia", 11))
        self.confidence_label.place(relx=0.5, rely=0.72, anchor="center")

        self.bar_bg = tk.Frame(self.root, bg="#1a1a1a", width=360, height=8)
        self.bar_bg.pack(pady=(0, 20))
        self.bar_bg.pack_propagate(False)

        self.bar_fill = tk.Frame(self.bar_bg, bg="#333333", height=8)
        self.bar_fill.place(x=0, y=0, width=0, height=8)

        self.status_var = tk.StringVar(value="Starting up...")
        tk.Label(self.root, textvariable=self.status_var,
            bg="#0f0f0f", fg="#444444", font=("Georgia", 9)).pack()

    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Select a tomato image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")])
        if not path:
            return
        self._show_image(path)
        self.status_var.set("Analysing...")
        self.result_label.config(text="—", fg="#333333")
        self.confidence_label.config(text="")
        self.bar_fill.place(x=0, y=0, width=0, height=8)
        threading.Thread(target=self._predict, args=(path,), daemon=True).start()

    def _show_image(self, path):
        img = Image.open(path).convert("RGB")
        img.thumbnail((360, 320), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self.img_label.config(image=photo, text="")
        self.img_label.image = photo

    def _predict(self, path):
        if model is None:
            self.status_var.set("Model still loading, please wait...")
            return

        # ── Step 1: Lightweight tomato check ─────────────
        if not is_likely_tomato(path):
            self.root.after(0, self._update_result, "Not a Tomato", None, "#888888")
            return

        # ── Step 2: Ripeness classification ──────────────
        img = image.load_img(path, target_size=IMG_SIZE)
        arr = image.img_to_array(img) / 255.0
        arr = np.expand_dims(arr, axis=0)

        prob = model.predict(arr, verbose=0)[0][0]
        idx  = int(prob > 0.7)
        label = CLASS_NAMES[idx]
        confidence = prob if idx == 0 else 1 - prob
        color = COLORS[idx]

        self.root.after(0, self._update_result, label, confidence, color)

    def _update_result(self, label, confidence, color):
        self.result_label.config(text=label.upper(), fg=color)

        if label == "Not a Tomato":
            self.confidence_label.config(
                text="Please upload a tomato image", fg="#666666")
            self.bar_fill.place(x=0, y=0, width=0, height=8)
            self.status_var.set("Not a tomato detected. Try a different image.")
        else:
            self.confidence_label.config(
                text=f"{confidence * 100:.1f}% confidence", fg="#888888")
            bar_width = int(360 * confidence)
            self.bar_fill.config(bg=color)
            self._animate_bar(0, bar_width)
            self.status_var.set("Done. Upload another image to classify again.")

    def _animate_bar(self, current, target):
        if current < target:
            current = min(current + 6, target)
            self.bar_fill.place(x=0, y=0, width=current, height=8)
            self.root.after(10, self._animate_bar, current, target)


if __name__ == "__main__":
    root = tk.Tk()
    app = TomatoApp(root)
    root.mainloop()