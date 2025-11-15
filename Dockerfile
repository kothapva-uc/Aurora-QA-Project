# Use a Python 3.10 slim image as the base
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the dependency list and install all packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and data ingestion script
# These are main.py and data_handler.py
COPY main.py .
COPY data_handler.py .

# IMPORTANT: Run the data handler to fetch API data and build the FAISS index.
# This ensures the index (faiss_index.bin, message_metadata.json) 
# is pre-loaded into the final container image layer.
RUN python data_handler.py

# Hugging Face Spaces uses port 7860 by default for Docker SDK apps
EXPOSE 7860

# Command to run the FastAPI application using uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]