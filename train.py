import tkinter as tk
from tkinter import filedialog, font
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image, ImageTk, ImageDraw, ImageFont
import numpy as np
import os
import threading

MODEL_PATH  = "tomato_classifier.keras"
IMG_SIZE    = (224, 224)
CLASS_NAMES = {0: "Ripe", 1: "Unripe"}
COLORS      = {0: "#27ae60", 1: "#e74c3c"}  # green / red

# ── Load model once at startup ───────────────────────────
model = None
def load_model():
    global model
    model = tf.keras.models.load_model(MODEL_PATH)

# ── Main App ─────────────────────────────────────────────
class TomatoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Tomato Ripeness Classifier")
        self.root.geometry("520x680")
        self.root.resizable(False, False)
        self.root.configure(bg="#0f0f0f")

        self._build_ui()

        # Load model in background so UI appears instantly
        threading.Thread(target=self._load_model_bg, daemon=True).start()

    def _load_model_bg(self):
        global model
        self.status_var.set("Loading model...")
        model = tf.keras.models.load_model(MODEL_PATH)
        self.status_var.set("Model ready. Upload a tomato image.")

    def _build_ui(self):
        # ── Title ────────────────────────────────────────
        tk.Label(
            self.root, text="🍅 Tomato Classifier",
            bg="#0f0f0f", fg="#ffffff",
            font=("Georgia", 22, "bold")
        ).pack(pady=(30, 4))

        tk.Label(
            self.root, text="Ripe or Unripe — instantly",
            bg="#0f0f0f", fg="#666666",
            font=("Georgia", 11, "italic")
        ).pack(pady=(0, 24))

        # ── Drop zone / image preview ────────────────────
        self.img_frame = tk.Frame(
            self.root, bg="#1a1a1a",
            width=360, height=320,
            highlightbackground="#333333",
            highlightthickness=1
        )
        self.img_frame.pack(pady=(0, 20))
        self.img_frame.pack_propagate(False)

        self.img_label = tk.Label(
            self.img_frame,
            text="Click 'Upload Image'\nto get started",
            bg="#1a1a1a", fg="#444444",
            font=("Georgia", 12)
        )
        self.img_label.place(relx=0.5, rely=0.5, anchor="center")

        # ── Upload button ────────────────────────────────
        self.upload_btn = tk.Button(
            self.root, text="Upload Image",
            command=self._upload_image,
            bg="#ffffff", fg="#0f0f0f",
            font=("Georgia", 12, "bold"),
            relief="flat", cursor="hand2",
            padx=32, pady=10
        )
        self.upload_btn.pack(pady=(0, 20))

        # ── Result card ──────────────────────────────────
        self.result_frame = tk.Frame(
            self.root, bg="#1a1a1a",
            width=360, height=110,
            highlightbackground="#333333",
            highlightthickness=1
        )
        self.result_frame.pack(pady=(0, 16))
        self.result_frame.pack_propagate(False)

        self.result_label = tk.Label(
            self.result_frame, text="—",
            bg="#1a1a1a", fg="#333333",
            font=("Georgia", 28, "bold")
        )
        self.result_label.place(relx=0.5, rely=0.38, anchor="center")

        self.confidence_label = tk.Label(
            self.result_frame, text="",
            bg="#1a1a1a", fg="#555555",
            font=("Georgia", 11)
        )
        self.confidence_label.place(relx=0.5, rely=0.72, anchor="center")

        # ── Confidence bar ───────────────────────────────
        self.bar_bg = tk.Frame(self.root, bg="#1a1a1a", width=360, height=8)
        self.bar_bg.pack(pady=(0, 20))
        self.bar_bg.pack_propagate(False)

        self.bar_fill = tk.Frame(self.bar_bg, bg="#333333", height=8)
        self.bar_fill.place(x=0, y=0, width=0, height=8)

        # ── Status ───────────────────────────────────────
        self.status_var = tk.StringVar(value="Starting up...")
        tk.Label(
            self.root, textvariable=self.status_var,
            bg="#0f0f0f", fg="#444444",
            font=("Georgia", 9)
        ).pack()

    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Select a tomato image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")]
        )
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
        self.img_label.image = photo  # keep reference

    def _predict(self, path):
        if model is None:
            self.status_var.set("Model still loading, please wait...")
            return

        img = image.load_img(path, target_size=IMG_SIZE)
        arr = image.img_to_array(img) / 255.0
        arr = np.expand_dims(arr, axis=0)

        prob = model.predict(arr, verbose=0)[0][0]
        idx  = int(prob > 0.5)
        label = CLASS_NAMES[idx]
        confidence = prob if prob > 0.5 else 1 - prob
        color = COLORS[idx]

        # Update UI on main thread
        self.root.after(0, self._update_result, label, confidence, color)

    def _update_result(self, label, confidence, color):
        self.result_label.config(
            text=label.upper(),
            fg=color
        )
        self.confidence_label.config(
            text=f"{confidence * 100:.1f}% confidence",
            fg="#888888"
        )

        # Animate confidence bar
        bar_width = int(360 * confidence)
        self.bar_fill.config(bg=color)
        self._animate_bar(0, bar_width)

        self.status_var.set("Done. Upload another image to classify again.")

    def _animate_bar(self, current, target):
        if current < target:
            current = min(current + 6, target)
            self.bar_fill.place(x=0, y=0, width=current, height=8)
            self.root.after(10, self._animate_bar, current, target)

# ── Run ──────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = TomatoApp(root)
    root.mainloop()