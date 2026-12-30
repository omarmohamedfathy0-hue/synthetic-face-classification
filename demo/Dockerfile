FROM python:3.12-slim
WORKDIR /demo
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY app.py .
ENV GRADIO_SERVER_NAME=0.0.0.0 HOME=/tmp
USER 10001:10001
EXPOSE 7860
ENTRYPOINT ["python", "app.py", "--checkpoint", "/weights/model.pt"]
