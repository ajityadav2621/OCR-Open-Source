from flask import Flask
from flask_cors import CORS
from app.routes.ocr_routes import ocr_bp
from app.middleware.error_handler import register_error_handlers
from utils.logger import logger


def create_app():
    app = Flask(__name__)
    CORS(app)

    app.register_blueprint(ocr_bp, url_prefix="/api/v1")
    register_error_handlers(app)

    # Initialise DB connection pool
    try:
        from db.connection import init_db
        init_db()
    except Exception as exc:
        logger.warning(
            f"[DB] Could not initialise DB pool: {exc}\n"
            f"     Requests will still work — DB logging will be skipped."
        )

    return app
