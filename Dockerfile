FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# The box scores are not copied into the image; mount the data folder at /app/data.
ENTRYPOINT ["python", "-m", "nba_predictor"]
CMD ["compare"]
