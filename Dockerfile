FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only PyTorch from PyTorch's own index (the default Linux wheels bring several GB of GPU libraries).
RUN pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY assets/ assets/
COPY .streamlit/ .streamlit/
COPY streamlit_app.py ui_icons.py start.sh ./
# a Windows checkout can give the script CRLF line endings, which bash cannot run
RUN sed -i 's/\r$//' start.sh

EXPOSE 8501
CMD ["bash", "start.sh"]
