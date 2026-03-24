from utils.file_handler import preprocess_and_encode

def get_processed_image(image_path: str):
    """Returns (base64_str, media_type, pil_image)"""
    return preprocess_and_encode(image_path)