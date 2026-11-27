FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BIND_HOST=0.0.0.0 \
    WEB_PORT=8080 \
    DNS_PORT=5353 \
    ANN_PORT_NETA=5354 \
    ANN_PORT_NETB=5355

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8080 5353/udp 5354/udp 5355/udp

HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/state', timeout=2).status==200 else 1)"

CMD ["python", "-m", "app.main"]
