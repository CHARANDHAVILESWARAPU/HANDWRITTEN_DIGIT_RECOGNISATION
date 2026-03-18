import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import threading
from datetime import datetime
from typing import List

class NotepadPanel(tk.Tk):
    """
    Tkinter-based GUI to display real-time prediction logs, confidence metrics,
    and LLM-generated interpretations. Runs in a parallel thread.
    """
    def __init__(self):
        super().__init__()
        
        # Window configuration
        self.title("Air-Draw Recognition Pad")
        self.geometry("400x700")
        self.configure(bg="#1e1e2e")
        self.protocol("WM_DELETE_WINDOW", self._on_closing)
        
        # Theme colors
        self.bg_color = "#1e1e2e"
        self.fg_color = "#cdd6f4"
        self.accent_color = "#89b4fa"
        self.success_color = "#a6e3a1"
        self.warning_color = "#f9e2af"
        self.danger_color = "#f38ba8"

        self._build_ui()

    def _build_ui(self):
        """Constructs all UI components."""
        # Title
        title_lbl = tk.Label(
            self, text="✏️ Digit Recognition Pad", 
            bg=self.bg_color, fg=self.accent_color, 
            font=("Helvetica", 16, "bold")
        )
        title_lbl.pack(pady=15)

        # ScrolledText for Prediction History
        self.history_text = scrolledtext.ScrolledText(
            self, wrap=tk.WORD, width=40, height=15,
            bg="#313244", fg=self.fg_color, 
            font=("Consolas", 11), borderwidth=0, padx=10, pady=10
        )
        self.history_text.pack(padx=20, pady=5, fill=tk.BOTH, expand=True)
        self.history_text.config(state=tk.DISABLED)

        # Confidence Bar Frame
        conf_frame = tk.Frame(self, bg=self.bg_color)
        conf_frame.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(conf_frame, text="Last Confidence:", bg=self.bg_color, fg=self.fg_color, font=("Helvetica", 10)).pack(side=tk.LEFT)
        
        # Custom Progressbar Style
        self.style = ttk.Style()
        self.style.theme_use('default')
        self.style.configure("green.Horizontal.TProgressbar", background=self.success_color)
        
        self.conf_bar = ttk.Progressbar(conf_frame, length=200, mode='determinate', style="green.Horizontal.TProgressbar")
        self.conf_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(10, 0))

        # LLM Response Box
        tk.Label(
            self, text="🤖 AI Interpretation:", 
            bg=self.bg_color, fg=self.accent_color, 
            font=("Helvetica", 12, "bold")
        ).pack(anchor=tk.W, padx=20, pady=(10, 0))

        self.llm_text = tk.Text(
            self, wrap=tk.WORD, width=40, height=4,
            bg="#313244", fg=self.success_color,
            font=("Helvetica", 11, "italic"), borderwidth=0, padx=10, pady=10
        )
        self.llm_text.pack(padx=20, pady=5, fill=tk.X)
        self.llm_text.insert(tk.END, "Waiting for sequence...")
        self.llm_text.config(state=tk.DISABLED)

        # Buttons Frame
        btn_frame = tk.Frame(self, bg=self.bg_color)
        btn_frame.pack(fill=tk.X, padx=20, pady=20)

        clear_btn = tk.Button(
            btn_frame, text="Clear Pad", command=self._clear_pad,
            bg=self.danger_color, fg="#11111b", font=("Helvetica", 10, "bold"), relief=tk.FLAT
        )
        clear_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        export_btn = tk.Button(
            btn_frame, text="Export to .txt", command=self._export_log,
            bg=self.accent_color, fg="#11111b", font=("Helvetica", 10, "bold"), relief=tk.FLAT
        )
        export_btn.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(5, 0))

    def add_prediction(self, digit: int, confidence: float, all_probs: List[float] = None):
        """Appends a new prediction to the scrolled text log."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}]  Digit: {digit}  (Conf: {confidence*100:.1f}%)\n"
        
        self.history_text.config(state=tk.NORMAL)
        self.history_text.insert(tk.END, log_entry)
        self.history_text.see(tk.END)
        self.history_text.config(state=tk.DISABLED)
        
        self.update_confidence_bar(confidence * 100)

    def update_confidence_bar(self, value: float):
        """Animates and colors the confidence progress bar."""
        self.conf_bar['value'] = value
        
        if value >= 90:
            self.style.configure("green.Horizontal.TProgressbar", background=self.success_color)
        elif value >= 70:
            self.style.configure("green.Horizontal.TProgressbar", background=self.warning_color)
        else:
            self.style.configure("green.Horizontal.TProgressbar", background=self.danger_color)

    def update_llm_response(self, text: str):
        """Updates the read-only LLM interpretation text box."""
        self.llm_text.config(state=tk.NORMAL)
        self.llm_text.delete(1.0, tk.END)
        self.llm_text.insert(tk.END, text)
        self.llm_text.config(state=tk.DISABLED)

    def _clear_pad(self):
        """Clears the history log."""
        self.history_text.config(state=tk.NORMAL)
        self.history_text.delete(1.0, tk.END)
        self.history_text.config(state=tk.DISABLED)
        self.update_llm_response("Waiting for sequence...")
        self.conf_bar['value'] = 0

    def _export_log(self):
        """Saves the contents of the history log to a text file."""
        content = self.history_text.get(1.0, tk.END).strip()
        if not content:
            messagebox.showinfo("Export", "Nothing to export!")
            return
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_filename = f"digits_{timestamp}.txt"
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=default_filename,
            title="Save Predictions Log",
            filetypes=(("Text Files", "*.txt"), ("All Files", "*.*"))
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("--- Air-Draw Recognition Log ---\n")
                    f.write(content)
                messagebox.showinfo("Success", f"Log saved to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save file:\n{e}")

    def _on_closing(self):
        """Handles graceful shutdown of the GUI thread."""
        self.destroy()

    def run_in_thread(self):
        """Launches the Tkinter mainloop in a daemon thread to prevent OpenCV blocking."""
        thread = threading.Thread(target=self.mainloop, daemon=True)
        thread.start()