FROM python:3.13-slim

# Create a non-root user (required by Hugging Face Spaces Docker SDK).
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    API_BASE_URL=http://127.0.0.1:8000

WORKDIR $HOME/app

# Install Python dependencies first to leverage Docker layer caching.
COPY --chown=user:user requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code only (never copy .env or local data).
COPY --chown=user:user app ./app
COPY --chown=user:user ui ./ui
COPY --chown=user:user scripts ./scripts
COPY --chown=user:user start.sh ./start.sh

# Normalize line endings in case start.sh was checked out with CRLF on Windows.
RUN sed -i 's/\r$//' start.sh \
    && chmod +x start.sh \
    && mkdir -p data/pdfs data/store \
    && chown -R user:user data

USER user

# Hugging Face Spaces routes traffic to app_port (default 7860).
EXPOSE 7860

CMD ["./start.sh"]
