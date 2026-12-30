web: sh -c 'test -f car_price_model.pkl || python train_model.py; exec gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120'
