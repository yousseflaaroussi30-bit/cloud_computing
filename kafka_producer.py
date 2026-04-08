# scripts/kafka_producer.py
import json
import time
import random
from datetime import datetime, timezone
from kafka import KafkaProducer

producer = KafkaProducer(bootstrap_servers='localhost:9092',
                         value_serializer=lambda v: json.dumps(v).encode('utf-8'))

symbols = ['AAPL','MSFT','GOOG','AMZN','TSLA']

def random_tick(symbol):
    price = round(100 + random.gauss(0, 1)*5 + random.uniform(-1,1), 2)
    return {
        "symbol": symbol,
        "price": price,
        "volume": random.randint(1, 1000),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

if __name__ == "__main__":
    try:
        while True:
            sym = random.choice(symbols)
            msg = random_tick(sym)
            producer.send('stocks', value=msg)
            print("sent:", msg)
            time.sleep(0.5)  # fréquence: un message toutes les 0.5s
    except KeyboardInterrupt:
        print("stopped.")
        producer.flush()
        producer.close()
