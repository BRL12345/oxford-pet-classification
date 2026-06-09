from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File
from fastapi import Request

from fastapi.responses import HTMLResponse

from fastapi.templating import Jinja2Templates

from PIL import Image

from infer import (
    predict_image,
    device
)

from config import (
    model_name,
    num_classes,
    model_save_path,
    model_version
)

# =========================
# FastAPI App
# =========================
app = FastAPI(
    title="Oxford Pet Classification API"
)

# =========================
# Templates
# =========================
templates = Jinja2Templates(
    directory="templates"
)

# =========================
# Home Page
# =========================
@app.get(
    "/",
    response_class=HTMLResponse
)
def home(
    request: Request
):

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,

            "model_name": model_name,

            "num_classes": num_classes,

            "device": str(device)
        }
    )

# =========================
# Health Check
# =========================
@app.get("/health")
def health():

    return {
        "status": "ok"
    }

# =========================
# Model Information
# =========================
@app.get("/model_info")
def model_info():

    return {

        "model_name": model_name,

        "model_version": model_version,

        "num_classes": num_classes,

        "device": str(device),

        "model_path": model_save_path
    }

# =========================
# API Predict
# =========================
@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    if not file.content_type.startswith(
        "image/"
    ):

        return {
            "error":
            "Please upload an image file"
        }

    image = Image.open(
        file.file
    )

    result = predict_image(
        image
    )

    return result

# =========================
# Web Predict
# =========================
@app.post(
    "/web_predict",
    response_class=HTMLResponse
)
async def web_predict(
    request: Request,
    file: UploadFile = File(...)
):

    if not file.content_type.startswith(
        "image/"
    ):

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,

                "model_name": model_name,

                "num_classes": num_classes,

                "device": str(device),

                "error":
                    "Please upload an image file"
            }
        )

    image = Image.open(
        file.file
    )

    result = predict_image(
        image
    )

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,

            "result": result,

            "model_name": model_name,

            "num_classes": num_classes,

            "device": str(device)
        }
    )