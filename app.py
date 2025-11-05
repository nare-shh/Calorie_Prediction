import tkinter as tk
from tkinter import ttk, messagebox
from predict import predict_calories
import os

class CaloriePredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Calorie Burn Predictor")
        self.root.geometry("500x600")
        self.root.resizable(False, False)
        
        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main frame
        main_frame = ttk.Frame(root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = tk.Label(
            main_frame,
            text="Calorie Burn Predictor",
            font=("Arial", 24, "bold"),
            fg="#2c3e50"
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Check if model exists
        if not os.path.exists('best_model.pkl') or not os.path.exists('scaler.pkl'):
            warning_label = tk.Label(
                main_frame,
                text="⚠️ Model files not found!\nPlease run model_training.py first.",
                font=("Arial", 12),
                fg="red",
                justify=tk.CENTER
            )
            warning_label.grid(row=1, column=0, columnspan=2, pady=20)
        
        # Gender
        tk.Label(main_frame, text="Gender:", font=("Arial", 12)).grid(
            row=2, column=0, sticky=tk.W, pady=10
        )
        self.gender_var = tk.StringVar(value="male")
        gender_frame = ttk.Frame(main_frame)
        gender_frame.grid(row=2, column=1, sticky=tk.W, pady=10)
        ttk.Radiobutton(
            gender_frame, text="Male", variable=self.gender_var, value="male"
        ).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(
            gender_frame, text="Female", variable=self.gender_var, value="female"
        ).pack(side=tk.LEFT, padx=5)
        
        # Age
        tk.Label(main_frame, text="Age (years):", font=("Arial", 12)).grid(
            row=3, column=0, sticky=tk.W, pady=10
        )
        self.age_var = tk.StringVar()
        age_entry = ttk.Entry(main_frame, textvariable=self.age_var, font=("Arial", 12))
        age_entry.grid(row=3, column=1, sticky=(tk.W, tk.E), pady=10)
        
        # Height
        tk.Label(main_frame, text="Height (cm):", font=("Arial", 12)).grid(
            row=4, column=0, sticky=tk.W, pady=10
        )
        self.height_var = tk.StringVar()
        height_entry = ttk.Entry(main_frame, textvariable=self.height_var, font=("Arial", 12))
        height_entry.grid(row=4, column=1, sticky=(tk.W, tk.E), pady=10)
        
        # Heart Rate
        tk.Label(main_frame, text="Heart Rate (bpm):", font=("Arial", 12)).grid(
            row=5, column=0, sticky=tk.W, pady=10
        )
        self.heart_rate_var = tk.StringVar()
        hr_entry = ttk.Entry(main_frame, textvariable=self.heart_rate_var, font=("Arial", 12))
        hr_entry.grid(row=5, column=1, sticky=(tk.W, tk.E), pady=10)
        
        # Body Temperature
        tk.Label(main_frame, text="Body Temp (°C):", font=("Arial", 12)).grid(
            row=6, column=0, sticky=tk.W, pady=10
        )
        self.body_temp_var = tk.StringVar()
        temp_entry = ttk.Entry(main_frame, textvariable=self.body_temp_var, font=("Arial", 12))
        temp_entry.grid(row=6, column=1, sticky=(tk.W, tk.E), pady=10)
        
        # Predict Button
        predict_btn = tk.Button(
            main_frame,
            text="Predict Calories",
            command=self.predict,
            font=("Arial", 14, "bold"),
            bg="#3498db",
            fg="white",
            cursor="hand2",
            padx=20,
            pady=10
        )
        predict_btn.grid(row=7, column=0, columnspan=2, pady=20)
        
        # Result Frame
        result_frame = tk.LabelFrame(
            main_frame,
            text="Prediction Result",
            font=("Arial", 12, "bold"),
            padx=20,
            pady=20
        )
        result_frame.grid(row=8, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        self.result_label = tk.Label(
            result_frame,
            text="Enter values and click predict",
            font=("Arial", 16),
            fg="#7f8c8d"
        )
        self.result_label.pack()
        
        # Configure grid weights
        main_frame.columnconfigure(1, weight=1)
    
    def validate_inputs(self):
        """Validate user inputs"""
        try:
            age = float(self.age_var.get())
            height = float(self.height_var.get())
            heart_rate = float(self.heart_rate_var.get())
            body_temp = float(self.body_temp_var.get())
            
            if age <= 0 or age > 120:
                raise ValueError("Age must be between 1 and 120")
            if height <= 0 or height > 300:
                raise ValueError("Height must be between 1 and 300 cm")
            if heart_rate <= 0 or heart_rate > 250:
                raise ValueError("Heart rate must be between 1 and 250 bpm")
            if body_temp < 30 or body_temp > 45:
                raise ValueError("Body temperature must be between 30 and 45°C")
            
            return age, height, heart_rate, body_temp
        except ValueError as e:
            messagebox.showerror("Invalid Input", str(e))
            return None
    
    def predict(self):
        """Make prediction based on user inputs"""
        # Check if model exists
        if not os.path.exists('best_model.pkl') or not os.path.exists('scaler.pkl'):
            messagebox.showerror(
                "Model Not Found",
                "Please run model_training.py first to train the model."
            )
            return
        
        # Validate inputs
        validation = self.validate_inputs()
        if validation is None:
            return
        
        age, height, heart_rate, body_temp = validation
        gender = self.gender_var.get()
        
        try:
            # Make prediction
            calories = predict_calories(gender, age, height, heart_rate, body_temp)
            
            # Display result
            self.result_label.config(
                text=f"🔥 {calories:.2f} Calories",
                font=("Arial", 20, "bold"),
                fg="#27ae60"
            )
        except Exception as e:
            messagebox.showerror("Prediction Error", f"An error occurred: {str(e)}")

def main():
    root = tk.Tk()
    app = CaloriePredictorApp(root)
    root.mainloop()

if __name__ == '__main__':
    main()