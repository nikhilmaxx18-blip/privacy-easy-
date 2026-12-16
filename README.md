# Screenshot Privacy Tracker
1. Install Tesseract (Windows: UB Mannheim installer, add to PATH; macOS: `brew install tesseract`; Ubuntu: `sudo apt install tesseract-ocr`).
2. `pip install -r requirements.txt`
3. `python app.py`, then open http://127.0.0.1:5000

Optional: set CONTACT_EMAIL. OCR is English only. For public hosting add HTTPS, a production server and rate limiting.
