web: sh -c 'python download_model.py && exec gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120'
