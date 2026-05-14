FROM python:3.11-slim

WORKDIR /app

# copy requirements first so docker can cache this layer
# if requirements.txt doesn't change, pip install won't rerun on rebuild
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the rest of the project
COPY . .

# expose port 8000
EXPOSE 8000

# run the FastAPI app using uvicorn
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
