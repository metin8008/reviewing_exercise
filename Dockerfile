FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY heat2d.py .

# Results are written here; mount a host folder to retrieve them
VOLUME /output

ENTRYPOINT ["python", "heat2d.py", "--out", "/output"]
# Default arguments (override by appending your own to `docker run`)
CMD ["--gif"]
