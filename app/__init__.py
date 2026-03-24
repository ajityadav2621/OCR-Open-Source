from flask import Flask
from flask_cors import CORS
from app.routes.ocr_routes import ocr_bp
from app.middleware.error_handler import register_error_handlers

def create_app():
    app = Flask(__name__)
    CORS(app)  # Allow all origins — restrict in production

    # Register blueprints
    app.register_blueprint(ocr_bp, url_prefix="/api/v1")

    # Register error handlers
    register_error_handlers(app)

    return app