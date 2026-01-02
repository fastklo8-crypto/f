# Расширенные настройки бота

# API ключи
BINANCE_API_KEY = "IEnWs12RgiRjYdNokPfwRGnBcblMHK7zbpXopM995L7LYCwHImsTdp7JqH4HvHmi"
BINANCE_API_SECRET = "Ea9VOltFROZZLu5rTwobOUuTJMPlR1lUQvV0AbQQKcomoh2taQjA6sjc89UWBzmL"
TELEGRAM_TOKEN = "8355268836:AAHpLANUaYDnAa5hL_hZs6Jd15A-lSYeK3s"

# Настройки анализа
ANALYSIS_SETTINGS = {
    # Таймфреймы для анализа
    'timeframes': ['1m', '5m', '15m', '1h', '4h', '1d'],
    
    # Количество свечей для каждого таймфрейма
    'limits': {
        '1m': 1000,
        '5m': 500,
        '15m': 300,
        '1h': 200,
        '4h': 100,
        '1d': 50
    },
    
    # Настройки моделей
    'models': {
        'lstm': {
            'sequence_length': 60,
            'epochs': 50,
            'batch_size': 32,
            'learning_rate': 0.001
        },
        'random_forest': {
            'n_estimators': 200,
            'max_depth': 20
        },
        'gradient_boosting': {
            'n_estimators': 150,
            'max_depth': 10
        }
    },
    
    # Пороги для сигналов
    'thresholds': {
        'buy_signal': 0.5,  # % изменения для сигнала покупки
        'sell_signal': -0.5, # % изменения для сигнала продажи
        'min_confidence': 0.6 # Минимальная уверенность для рассылки
    }
}

# Список монет для анализа
TOP_COINS = [
    'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT',
    'ADAUSDT', 'AVAXUSDT', 'DOGEUSDT', 'DOTUSDT', 'MATICUSDT',
    'LINKUSDT', 'LTCUSDT', 'UNIUSDT', 'ATOMUSDT', 'ETCUSDT'
]

# Источники данных настроений
SENTIMENT_SOURCES = {
    'twitter': False,  # Требуется Twitter API
    'reddit': False,   # Требуется Reddit API
    'news': False,     # Требуется News API
    'fear_greed': True # Бесплатный API
}

# Интервалы обновления (в секундах)
UPDATE_INTERVALS = {
    'scheduled_analysis': 3600,  # Каждый час
    'model_saving': 3600,        # Сохранение моделей каждый час
    'cleanup': 3600              # Очистка файлов каждый час
}

# Настройки безопасности
SECURITY = {
    'max_predictions_per_minute': 10,
    'rate_limit_per_user': 30,
    'max_chart_size_mb': 5
}

# Настройки логирования
LOGGING = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'bot.log',
    'max_size_mb': 10,
    'backup_count': 5
}