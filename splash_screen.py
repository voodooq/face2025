import tkinter as tk
import os

STATUS_FILE = 'splash_status.txt'

class SplashScreen(tk.Tk):
    def __init__(self):
        super().__init__()
        self.overrideredirect(True)
        width = 300
        height = 150
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        x = (screen_width // 2) - (width // 2)
        y = (screen_height // 2) - (height // 2)
        self.geometry(f'{width}x{height}+{x}+{y}')

        self.label = tk.Label(self, text="正在启动程序...", font=("Helvetica", 12))
        self.label.pack(pady=20)
        
        self.progress_label = tk.Label(self, text="", font=("Helvetica", 10))
        self.progress_label.pack(pady=5)

        self.update_status()

    def update_status(self):
        try:
            if os.path.exists(STATUS_FILE):
                with open(STATUS_FILE, 'r', encoding='utf-8') as f:
                    status = f.read().strip()
                    self.progress_label.config(text=status)
            else:
                # If file is deleted, it's a signal to close
                self.destroy()
                return
        except Exception as e:
            self.progress_label.config(text=f"Error: {e}")

        self.after(200, self.update_status) # Check for new messages every 200ms

if __name__ == '__main__':
    splash = SplashScreen()
    splash.mainloop()