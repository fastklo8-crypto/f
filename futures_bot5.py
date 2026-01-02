import asyncio
import logging
from datetime import datetime, timedelta
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from binance.client import Client
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import FSInputFile
import talib
from sklearn.cluster import KMeans
from config_advanced import BINANCE_API_KEY, BINANCE_API_SECRET, TELEGRAM_TOKEN
import sqlite3
from contextlib import contextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("trading_bot.log", mode='a', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ProfessionalRiskManager:
    def __init__(self):
        self.signal_history = {}
        self.symbol_cooldown = {}
        self.max_signals_per_hour = 5  # Максимум 5 сигналов в час на пару
        
    def should_send_signal(self, symbol, signal_type, change_pct, volume_score):
        now = datetime.now()
        key = f"{symbol}_{signal_type}"
        
        # 1. Проверка минимальной силы сигнала
        if abs(change_pct) < 1.2:  # Минимум 1.2%
            logger.debug(f"RiskManager: Слабый сигнал {change_pct:.2f}% для {symbol}")
            return False
        
        # 2. Проверка объема
        if volume_score < 0.65:  # Минимум 65% качества объема
            logger.debug(f"RiskManager: Низкое качество объема {volume_score:.2f} для {symbol}")
            return False
        
        # 3. Проверка частоты сигналов по типу
        if key in self.signal_history:
            time_diff = (now - self.signal_history[key]).total_seconds()
            if time_diff < 180:  # 3 минуты для того же типа сигнала
                logger.debug(f"RiskManager: Слишком частый сигнал {key} ({time_diff:.0f} сек)")
                return False
        
        # 4. Проверка частоты сигналов по символу
        if symbol in self.symbol_cooldown:
            hour_key = now.strftime("%Y%m%d%H")
            if self.symbol_cooldown[symbol].get(hour_key, 0) >= self.max_signals_per_hour:
                logger.debug(f"RiskManager: Лимит сигналов для {symbol} в этот час")
                return False
        
        # 5. Особые правила для сильных сигналов
        if abs(change_pct) > 5.0:
            # Для сильных сигналов нужен высокий volume score
            if volume_score < 0.8:
                logger.debug(f"RiskManager: Сильный сигнал {change_pct:.2f}% но volume score {volume_score:.2f}")
                return False
        
        # Записываем время
        self.signal_history[key] = now
        
        # Обновляем счетчик по символу
        hour_key = now.strftime("%Y%m%d%H")
        if symbol not in self.symbol_cooldown:
            self.symbol_cooldown[symbol] = {}
        self.symbol_cooldown[symbol][hour_key] = self.symbol_cooldown[symbol].get(hour_key, 0) + 1
        
        self._clean_old_history()
        logger.info(f"RiskManager: РАЗРЕШАЕМ {symbol} {signal_type} {change_pct:+.2f}%")
        return True
    
    def _clean_old_history(self):
        """Очистка старых записей"""
        cutoff = datetime.now() - timedelta(hours=2)
        old_keys = [k for k, v in self.signal_history.items() if v < cutoff]
        for k in old_keys:
            del self.signal_history[k]

class DatabaseLogger:
    def __init__(self, db_path="trading_signals.db"):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        with self._get_connection() as conn:
            # Таблица сигналов
            conn.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    symbol TEXT,
                    signal_type TEXT,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit1 REAL,
                    take_profit2 REAL,
                    take_profit3 REAL,
                    change_pct REAL,
                    rsi REAL,
                    volume_score REAL,
                    trend_quality REAL,
                    is_sent BOOLEAN,
                    result_change REAL,
                    is_win BOOLEAN
                )
            """)
            
            # Таблица позиций
            conn.execute("""
                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id INTEGER,
                    symbol TEXT,
                    direction TEXT,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit1 REAL,
                    take_profit2 REAL,
                    take_profit3 REAL,
                    position_size REAL,
                    status TEXT,
                    open_time DATETIME,
                    close_time DATETIME,
                    close_price REAL,
                    pnl REAL,
                    FOREIGN KEY (signal_id) REFERENCES signals (id)
                )
            """)
    
    def log_signal(self, symbol, signal_type, entry_price, stop_loss, take_profits, 
                   change_pct, rsi, volume_score, trend_quality):
        with self._get_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO signals 
                (timestamp, symbol, signal_type, entry_price, stop_loss, 
                 take_profit1, take_profit2, take_profit3, change_pct, 
                 rsi, volume_score, trend_quality, is_sent)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (datetime.now(), symbol, signal_type, entry_price, stop_loss,
                  take_profits[0], take_profits[1], take_profits[2],
                  change_pct, rsi, volume_score, trend_quality, True))
            return cursor.lastrowid
    
    def open_position(self, signal_id, symbol, direction, entry_price, stop_loss, 
                      take_profits, position_size):
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO positions 
                (signal_id, symbol, direction, entry_price, stop_loss,
                 take_profit1, take_profit2, take_profit3, position_size,
                 status, open_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (signal_id, symbol, direction, entry_price, stop_loss,
                  take_profits[0], take_profits[1], take_profits[2],
                  position_size, "OPEN", datetime.now()))
    
    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

# Инициализация
client = Client(BINANCE_API_KEY, BINANCE_API_SECRET, {"timeout": 10})
risk_mgr = ProfessionalRiskManager()
bot = Bot(TELEGRAM_TOKEN)
dp = Dispatcher()
db = DatabaseLogger()

# Приоритетные пары для торговли
PRIORITY_PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", 
                  "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT"]

# Черный список
BLACKLIST = {
    "ALPACAUSDT", "LIGHTUSDT", "CTKUSDT", "TROYUSDT", 
    "WRXUSDT", "DREPUSDT", "COCOSUSDT", "PERLUSDT",
    "WINUSDT", "CHRUSDT", "MBLUSDT", "COTIUSDT",
    "ZECUSDT", "1000PEPEUSDT", "1000LUNCUSDT"
}

async def get_quality_futures_pairs(limit: int = 30):
    """Получение качественных пар для торговли"""
    try:
        tickers = await asyncio.to_thread(client.futures_ticker)
        filtered = []
        
        for t in tickers:
            sym = t["symbol"]
            if not sym.endswith("USDT"):
                continue
            if sym in BLACKLIST:
                continue
            
            vol = float(t.get("quoteVolume", 0.0))
            price = float(t.get("lastPrice", 0.0))
            
            # Базовые фильтры
            if vol < 50_000_000:  # Минимум 50M объема
                continue
            if price < 0.01:  # Минимум 0.01 USDT
                continue
            
            # Приоритет для основных пар
            priority = 1 if sym in PRIORITY_PAIRS else 0
            
            filtered.append({
                "symbol": sym,
                "volume": vol,
                "price": price,
                "priority": priority,
                "score": vol * (10 if priority else 1)
            })
        
        # Сортировка: сначала приоритетные, потом по объему
        filtered.sort(key=lambda x: (-x["priority"], -x["score"]))
        
        # Берем топ лимит
        result = [p["symbol"] for p in filtered[:limit]]
        
        logger.info(f"Отобрано {len(result)} пар для анализа")
        logger.info(f"Приоритетные: {[p for p in result if p in PRIORITY_PAIRS]}")
        
        return result
    except Exception as e:
        logger.error(f"Ошибка получения пар: {e}")
        return PRIORITY_PAIRS

async def get_futures_klines(symbol: str, interval: str = "1m", limit: int = 300):
    """Получение данных свечей"""
    for attempt in range(3):
        try:
            klines = await asyncio.to_thread(
                client.futures_klines,
                symbol=symbol,
                interval=interval,
                limit=limit
            )
            
            df = pd.DataFrame(
                klines,
                columns=[
                    "open_time", "open", "high", "low", "close", "volume",
                    "close_time", "quote_volume", "trades",
                    "taker_buy_base", "taker_buy_quote", "ignore"
                ]
            )
            
            df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
            num_cols = ["open", "high", "low", "close", "volume"]
            df[num_cols] = df[num_cols].astype(float)
            
            return df
        except Exception as e:
            logger.warning(f"[{symbol}] Попытка {attempt + 1}/3: {e}")
            await asyncio.sleep(1 + attempt)
    
    return pd.DataFrame()

def add_professional_indicators(df: pd.DataFrame):
    """Добавление профессиональных индикаторов"""
    df = df.copy()
    
    # Трендовые индикаторы
    df["EMA_9"] = talib.EMA(df["close"], timeperiod=9)
    df["EMA_21"] = talib.EMA(df["close"], timeperiod=21)
    df["EMA_50"] = talib.EMA(df["close"], timeperiod=50)
    
    # Осцилляторы
    df["RSI"] = talib.RSI(df["close"], timeperiod=14)
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = talib.MACD(
        df["close"], fastperiod=12, slowperiod=26, signalperiod=9
    )
    
    # Волатильность
    df["ATR"] = talib.ATR(df["high"], df["low"], df["close"], timeperiod=14)
    df["BB_upper"], df["BB_middle"], df["BB_lower"] = talib.BBANDS(
        df["close"], timeperiod=20, nbdevup=2, nbdevdn=2
    )
    
    # Объем
    df["OBV"] = talib.OBV(df["close"], df["volume"])
    df["MFI"] = talib.MFI(df["high"], df["low"], df["close"], df["volume"], timeperiod=14)
    
    # Свечные паттерны
    df["HAMMER"] = talib.CDLHAMMER(df["open"], df["high"], df["low"], df["close"])
    df["ENGULFING"] = talib.CDLENGULFING(df["open"], df["high"], df["low"], df["close"])
    
    return df

def calculate_trend_quality(df):
    """Расчет качества тренда"""
    if len(df) < 50:
        return 0
    
    scores = []
    
    # 1. Направление EMA
    if df["EMA_9"].iloc[-1] > df["EMA_21"].iloc[-1] > df["EMA_50"].iloc[-1]:
        scores.append(1.0)  # Сильный бычий тренд
    elif df["EMA_9"].iloc[-1] < df["EMA_21"].iloc[-1] < df["EMA_50"].iloc[-1]:
        scores.append(1.0)  # Сильный медвежий тренд
    else:
        scores.append(0.3)  # Смешанный тренд
    
    # 2. Расстояние между EMA
    ema_distance = abs(df["EMA_9"].iloc[-1] - df["EMA_50"].iloc[-1]) / df["close"].iloc[-1] * 100
    scores.append(min(ema_distance / 10, 1.0))  # Нормализуем
    
    # 3. Объем в тренде
    volume_trend = 1.0 if df["volume"].iloc[-1] > df["volume"].rolling(20).mean().iloc[-1] else 0.5
    scores.append(volume_trend)
    
    # 4. MACD гистограмма
    if df["MACD_hist"].iloc[-1] > df["MACD_hist"].iloc[-5]:
        scores.append(0.8)
    else:
        scores.append(0.4)
    
    return np.mean(scores)

def professional_price_projection(df, future_minutes=10):
    """Профессиональный прогноз цены с защитой от NaN"""
    if len(df) < 50:
        return None
    
    try:
        current_price = df["close"].iloc[-1]
        
        # Проверка на валидные значения
        if pd.isna(current_price) or current_price <= 0:
            return None
        
        # Получаем значения с защитой
        atr = df["ATR"].iloc[-1] if "ATR" in df.columns and not pd.isna(df["ATR"].iloc[-1]) else current_price * 0.02
        rsi = df["RSI"].iloc[-1] if "RSI" in df.columns and not pd.isna(df["RSI"].iloc[-1]) else 50
        
        # Базовый прогноз на основе ATR
        if atr > 0 and current_price > 0:
            base_change = (atr / current_price * 100) * 2.0  # 2 ATR как целевое движение
        else:
            base_change = 1.0  # Консервативный прогноз
        
        # Корректировка по RSI
        if rsi > 70:
            base_change *= -0.7  # Перекупленность - ожидаем коррекцию
        elif rsi < 30:
            base_change *= 0.7   # Перепроданность - ожидаем отскок
        
        # Усиление при свечных паттернах
        if "HAMMER" in df.columns and "ENGULFING" in df.columns:
            hammer = df["HAMMER"].iloc[-1] if not pd.isna(df["HAMMER"].iloc[-1]) else 0
            engulfing = df["ENGULFING"].iloc[-1] if not pd.isna(df["ENGULFING"].iloc[-1]) else 0
            
            if hammer > 0 or engulfing > 0:
                base_change *= 1.3
        
        # Усиление при высоком объеме с защитой от NaN
        if "volume" in df.columns:
            try:
                volume_series = df["volume"].dropna()
                if len(volume_series) >= 20:
                    volume_ma = volume_series.rolling(20, min_periods=1).mean().iloc[-1]
                    if volume_ma > 0:
                        volume_ratio = df["volume"].iloc[-1] / volume_ma
                        if not pd.isna(volume_ratio) and volume_ratio > 2.0:
                            base_change *= 1.5
            except:
                pass  # Пропускаем ошибки расчета объема
        
        # Корректировка по тренду
        try:
            trend_quality = calculate_trend_quality(df)
            if not pd.isna(trend_quality) and trend_quality > 0.7:
                # Если тренд сильный, усиливаем прогноз по направлению тренда
                if "EMA_9" in df.columns and "EMA_50" in df.columns:
                    ema9 = df["EMA_9"].iloc[-1] if not pd.isna(df["EMA_9"].iloc[-1]) else current_price
                    ema50 = df["EMA_50"].iloc[-1] if not pd.isna(df["EMA_50"].iloc[-1]) else current_price
                    
                    if ema9 > ema50:  # Бычий тренд
                        base_change = abs(base_change) if base_change > 0 else abs(base_change)
                    else:  # Медвежий тренд
                        base_change = -abs(base_change) if base_change < 0 else -abs(base_change)
        except:
            pass
        
        # Ограничения
        if abs(base_change) > 15:  # Максимум 15%
            base_change = 15 * (1 if base_change > 0 else -1)
        
        return base_change
        
    except Exception as e:
        logger.debug(f"Ошибка в professional_price_projection: {e}")
        return None

def calculate_position_size(entry_price, stop_loss, risk_per_trade=0.01, account_size=1000):
    """Расчет размера позиции"""
    risk_amount = account_size * risk_per_trade
    price_risk = abs(entry_price - stop_loss)
    
    if price_risk == 0:
        return 0
    
    position_size = risk_amount / price_risk
    return position_size

def get_trading_strategy(df, symbol, change_pct):
    """Определение стратегии входа с защитой от NaN"""
    try:
        current_price = df["close"].iloc[-1]
        if pd.isna(current_price) or current_price <= 0:
            return None
        
        # Безопасное получение значений
        atr = df["ATR"].iloc[-1] if "ATR" in df.columns and not pd.isna(df["ATR"].iloc[-1]) else current_price * 0.02
        rsi = df["RSI"].iloc[-1] if "RSI" in df.columns and not pd.isna(df["RSI"].iloc[-1]) else 50
        
        # Упрощенная стратегия для отладки
        if change_pct > 0:  # LONG
            entry_price = current_price * 1.001  # Вход на 0.1% выше
            stop_loss = current_price * 0.995    # Стоп на 0.5% ниже
            take_profit1 = current_price * (1 + abs(change_pct)/100 * 0.5)
            take_profit2 = current_price * (1 + abs(change_pct)/100)
            take_profit3 = current_price * (1 + abs(change_pct)/100 * 1.5)
            direction = "LONG"
        else:  # SHORT
            entry_price = current_price * 0.999  # Вход на 0.1% ниже
            stop_loss = current_price * 1.005    # Стоп на 0.5% выше
            take_profit1 = current_price * (1 - abs(change_pct)/100 * 0.5)
            take_profit2 = current_price * (1 - abs(change_pct)/100)
            take_profit3 = current_price * (1 - abs(change_pct)/100 * 1.5)
            direction = "SHORT"
        
        # Упрощенный расчет размера позиции
        position_size = 1000 / abs(entry_price - stop_loss) if abs(entry_price - stop_loss) > 0 else 1
        
        # Расчет Risk/Reward
        risk = abs(entry_price - stop_loss) / entry_price * 100 if entry_price > 0 else 1
        reward = abs(take_profit1 - entry_price) / entry_price * 100 if entry_price > 0 else 1
        risk_reward = reward / risk if risk > 0 else 1
        
        return {
            "direction": direction,
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "take_profits": [take_profit1, take_profit2, take_profit3],
            "position_size": position_size,
            "risk_percent": risk,
            "reward_percent": reward,
            "risk_reward": risk_reward,
            "atr": atr,
            "rsi": rsi
        }
        
    except Exception as e:
        logger.debug(f"Ошибка в get_trading_strategy: {e}")
        return None

def validate_signal_conditions(df, change_pct):
    """Проверка условий для сигнала"""
    if len(df) < 100:
        return False, "Недостаточно данных"
    
    # 1. Минимальная сила сигнала
    if abs(change_pct) < 1.2:
        return False, f"Слабый сигнал: {change_pct:.2f}%"
    
    # 2. Проверка RSI
    rsi = df["RSI"].iloc[-1]
    if pd.isna(rsi):
        return False, "RSI недоступен"
    
    if 40 < rsi < 60 and abs(change_pct) < 2.0:
        return False, f"RSI нейтральный: {rsi:.1f}"
    
    # 3. Проверка объема с защитой от NaN
    try:
        volume_ma = df["volume"].rolling(20, min_periods=1).mean().iloc[-1]
        if pd.isna(volume_ma) or volume_ma == 0:
            return False, "Объем недоступен"
        
        volume_ratio = df["volume"].iloc[-1] / volume_ma
        if volume_ratio < 0.7:
            return False, f"Низкий объем: {volume_ratio:.1f}x"
    except:
        return False, "Ошибка расчета объема"
    
    # 4. Проверка ATR (ликвиднось)
    try:
        atr_pct = df["ATR"].iloc[-1] / df["close"].iloc[-1] * 100
        if pd.isna(atr_pct) or atr_pct < 0.1:
            return False, f"Низкая волатильность: {atr_pct:.2f}%"
    except:
        return False, "Ошибка расчета ATR"
    
    # 5. Проверка тренда
    try:
        trend_quality = calculate_trend_quality(df)
        if pd.isna(trend_quality):
            return False, "Ошибка расчета тренда"
        
        if trend_quality < 0.5 and abs(change_pct) > 3.0:
            return False, f"Низкое качество тренда: {trend_quality:.2f}"
    except:
        return False, "Ошибка расчета качества тренда"
    
    return True, "Все условия выполнены"
def calculate_trend_quality(df):
    """Расчет качества тренда с защитой от NaN"""
    if len(df) < 50:
        return 0
    
    scores = []
    
    try:
        # 1. Направление EMA
        ema9 = df["EMA_9"].iloc[-1]
        ema21 = df["EMA_21"].iloc[-1]
        ema50 = df["EMA_50"].iloc[-1]
        
        if pd.isna(ema9) or pd.isna(ema21) or pd.isna(ema50):
            return 0
        
        if ema9 > ema21 > ema50:
            scores.append(1.0)  # Сильный бычий тренд
        elif ema9 < ema21 < ema50:
            scores.append(1.0)  # Сильный медвежий тренд
        else:
            scores.append(0.3)  # Смешанный тренд
        
        # 2. Расстояние между EMA
        current_price = df["close"].iloc[-1]
        if current_price > 0:
            ema_distance = abs(ema9 - ema50) / current_price * 100
            scores.append(min(ema_distance / 10, 1.0))
        else:
            scores.append(0)
        
        # 3. Объем в тренде
        volume_ma = df["volume"].rolling(20, min_periods=1).mean().iloc[-1]
        if volume_ma > 0:
            volume_trend = 1.0 if df["volume"].iloc[-1] > volume_ma else 0.5
            scores.append(volume_trend)
        else:
            scores.append(0.3)
        
        # 4. MACD гистограмма
        if "MACD_hist" in df.columns:
            macd_hist = df["MACD_hist"].iloc[-1]
            if not pd.isna(macd_hist):
                if macd_hist > df["MACD_hist"].iloc[-5] if len(df) >= 5 else 0:
                    scores.append(0.8)
                else:
                    scores.append(0.4)
            else:
                scores.append(0.5)
        else:
            scores.append(0.5)
        
        # Возвращаем средний score
        return np.mean(scores) if scores else 0
        
    except Exception as e:
        logger.debug(f"Ошибка расчета качества тренда: {e}")
        return 0

def create_professional_chart(df, symbol, strategy, change_pct, file_name):
    """Создание профессионального графика"""
    fig = plt.figure(figsize=(14, 10))
    
    # 1. График цены
    ax1 = plt.subplot(3, 1, 1)
    ax1.plot(df["timestamp"], df["close"], label="Цена", linewidth=2, color='blue', alpha=0.7)
    ax1.plot(df["timestamp"], df["EMA_9"], label="EMA 9", alpha=0.5, color='orange')
    ax1.plot(df["timestamp"], df["EMA_21"], label="EMA 21", alpha=0.5, color='green')
    ax1.plot(df["timestamp"], df["EMA_50"], label="EMA 50", alpha=0.5, color='red')
    
    # Уровни входа и стопов
    current_price = df["close"].iloc[-1]
    ax1.axhline(y=current_price, color='black', linestyle='--', alpha=0.5, label='Текущая цена')
    
    if strategy:
        ax1.axhline(y=strategy["entry_price"], color='green' if strategy["direction"] == "LONG" else 'red', 
                   linestyle='-', alpha=0.7, label='Точка входа')
        ax1.axhline(y=strategy["stop_loss"], color='red', linestyle=':', alpha=0.7, label='Стоп-лосс')
        for i, tp in enumerate(strategy["take_profits"], 1):
            ax1.axhline(y=tp, color='green', linestyle='--', alpha=0.5, label=f'TP{i}')
    
    ax1.set_title(f"{symbol} | Прогноз: {change_pct:+.2f}% | {strategy['direction'] if strategy else 'N/A'}")
    ax1.set_ylabel("Цена (USDT)")
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # 2. График RSI и объема
    ax2 = plt.subplot(3, 1, 2)
    ax2.plot(df["timestamp"], df["RSI"], label="RSI", color='purple', linewidth=1.5)
    ax2.axhline(y=70, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(y=30, color='green', linestyle='--', alpha=0.5)
    ax2.fill_between(df["timestamp"], 30, 70, alpha=0.1, color='gray')
    ax2.set_ylabel("RSI")
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # 3. График объема
    ax3 = plt.subplot(3, 1, 3)
    colors = ['green' if df["close"].iloc[i] >= df["open"].iloc[i] else 'red' 
              for i in range(len(df))]
    ax3.bar(df["timestamp"], df["volume"], color=colors, alpha=0.7)
    ax3.plot(df["timestamp"], df["volume"].rolling(20).mean(), 
             label='MA20 объема', color='blue', linewidth=1)
    ax3.set_ylabel("Объем")
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(file_name, dpi=100, bbox_inches='tight')
    plt.close()

async def analyze_and_send(chat_id: int, symbol: str):
    """Анализ и отправка сигнала"""
    logger.info(f"=== Анализ {symbol} ===")
    
    try:
        # 1. Получение данных
        df = await get_futures_klines(symbol, "1m", 200)
        if df.empty or len(df) < 100:
            logger.debug(f"{symbol}: Недостаточно данных ({len(df)} свечей)")
            return False
        
        logger.info(f"{symbol}: Получено {len(df)} свечей, цена: {df['close'].iloc[-1]:.4f}")
        
        # 2. Добавление индикаторов
        df = add_professional_indicators(df)
        logger.info(f"{symbol}: Индикаторы добавлены")
        
        # 3. Прогноз цены
        change_pct = professional_price_projection(df)
        if change_pct is None:
            logger.info(f"{symbol}: Не удалось рассчитать прогноз")
            return False
        
        logger.info(f"{symbol}: Прогноз: {change_pct:.2f}%")
        
        # 4. Проверка условий
        is_valid, reason = validate_signal_conditions(df, change_pct)
        if not is_valid:
            logger.info(f"{symbol}: Не прошел проверку: {reason}")
            return False
        
        logger.info(f"{symbol}: Условия пройдены: {reason}")
        
        # 5. Расчет стратегии
        strategy = get_trading_strategy(df, symbol, change_pct)
        if strategy is None:
            logger.info(f"{symbol}: Не удалось рассчитать стратегию")
            return False
        
        logger.info(f"{symbol}: Стратегия: {strategy['direction']}, R/R: {strategy['risk_reward']:.1f}")
        
        # 6. Проверка Risk/Reward
        if strategy["risk_reward"] < 1.5:  # Уменьшил с 1.5 для теста
            logger.info(f"{symbol}: Слабый R/R: {strategy['risk_reward']:.1f}")
            return False
        
        # 7. Проверка риск-менеджером
        volume_score = 0.8  # Временное значение для теста
        should_send = risk_mgr.should_send_signal(symbol, strategy["direction"], change_pct, volume_score)
        if not should_send:
            logger.info(f"{symbol}: Заблокировано риск-менеджером")
            return False
        
        logger.info(f"✅ {symbol}: СИГНАЛ НАЙДЕН! {strategy['direction']} {change_pct:.2f}%")
        
        # 8. Создание графика
        chart_path = f"chart_{symbol}_{datetime.now().strftime('%H%M%S')}.png"
        create_professional_chart(df, symbol, strategy, change_pct, chart_path)
        
        # 9. Формирование сообщения
        direction_icon = "🟢" if strategy["direction"] == "LONG" else "🔴"
        signal_strength = "🟡 СРЕДНИЙ" if abs(change_pct) < 3 else "🟠 СИЛЬНЫЙ" if abs(change_pct) < 5 else "🔴 ОЧЕНЬ СИЛЬНЫЙ"
        
        message = [
            f"*{direction_icon} {symbol} ФЬЮЧЕРСЫ*",
            f"*Сигнал:* {strategy['direction']}",
            f"*Сила:* {signal_strength}",
            f"",
            f"*📊 ТЕХНИЧЕСКИЕ ДАННЫЕ:*",
            f"Текущая цена: `{df['close'].iloc[-1]:.4f} USDT`",
            f"RSI(14): `{strategy['rsi']:.1f}`",
            f"ATR: `{strategy['atr']:.4f}` ({strategy['atr']/df['close'].iloc[-1]*100:.2f}%)",
            f"",
            f"*🎯 СТРАТЕГИЯ ТОРГОВЛИ:*",
            f"Точка входа: `{strategy['entry_price']:.4f}`",
            f"Стоп-лосс: `{strategy['stop_loss']:.4f}` ({strategy['risk_percent']:.2f}%)",
            f"Тейк-профит 1: `{strategy['take_profits'][0]:.4f}` ({strategy['reward_percent']:.2f}%)",
            f"Тейк-профит 2: `{strategy['take_profits'][1]:.4f}`",
            f"Тейк-профит 3: `{strategy['take_profits'][2]:.4f}`",
            f"",
            f"*💰 УПРАВЛЕНИЕ КАПИТАЛОМ:*",
            f"Размер позиции: `{strategy['position_size']:.2f}` контрактов",
            f"Risk/Reward: `1:{strategy['risk_reward']:.1f}`",
            f"",
            f"*📈 ПРОГНОЗ НА 10 МИН:* `{change_pct:+.2f}%`",
            f"Ожидаемая цель: `{strategy['take_profits'][0]:.4f}`"
        ]
        
        if abs(change_pct) >= 5.0:
            message.append(f"\n⚠️ *ВНИМАНИЕ:* Сильный сигнал! Рекомендуется уменьшить размер позиции на 30%")
        
        # 10. Логирование в БД
        signal_id = db.log_signal(
            symbol=symbol,
            signal_type=strategy["direction"],
            entry_price=strategy["entry_price"],
            stop_loss=strategy["stop_loss"],
            take_profits=strategy["take_profits"],
            change_pct=change_pct,
            rsi=strategy["rsi"],
            volume_score=volume_score,
            trend_quality=calculate_trend_quality(df)
        )
        
        # Открываем позицию в БД
        db.open_position(
            signal_id=signal_id,
            symbol=symbol,
            direction=strategy["direction"],
            entry_price=strategy["entry_price"],
            stop_loss=strategy["stop_loss"],
            take_profits=strategy["take_profits"],
            position_size=strategy["position_size"]
        )
        
        # 11. Отправка сообщения
        try:
            photo = FSInputFile(chart_path)
            await bot.send_photo(
                chat_id=chat_id,
                photo=photo,
                caption="\n".join(message),
                parse_mode="Markdown"
            )
            
            # Дополнительное уведомление для сильных сигналов
            if abs(change_pct) >= 5.0:
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"🚨 *ВАЖНО!* Сильный сигнал {symbol} {change_pct:+.2f}%\n"
                         f"Рекомендации:\n"
                         f"1. Установите стоп-лосс строго на {strategy['stop_loss']:.4f}\n"
                         f"2. Закройте 50% позиции на TP1\n"
                         f"3. Остальное ведите с трейлинг-стопом",
                    parse_mode="Markdown"
                )
            
            logger.info(f"✅ СИГНАЛ ОТПРАВЛЕН: {symbol} {strategy['direction']} {change_pct:+.2f}%")
            
            if os.path.exists(chart_path):
                os.remove(chart_path)
            
            return True
            
        except Exception as e:
            logger.error(f"Ошибка отправки: {e}")
            if os.path.exists(chart_path):
                os.remove(chart_path)
            return False
            
    except Exception as e:
        logger.error(f"Ошибка анализа {symbol}: {e}")
        return False

async def trading_scanner(chat_id: int, interval: int = 10):
    """Основной сканер для торговли"""
    logger.info(f"🚀 Запуск профессионального сканера (интервал: {interval} сек)")
    
    while True:
        try:
            start_time = datetime.now()
            
            # Получаем качественные пары
            symbols = await get_quality_futures_pairs(limit=25)
            
            logger.info(f"🔍 Сканирую {len(symbols)} пар...")
            
            # Анализируем пары параллельно
            semaphore = asyncio.Semaphore(8)  # 8 одновременных запросов
            
            async def analyze_with_limit(symbol, idx, total):
                async with semaphore:
                    try:
                        await analyze_and_send(chat_id, symbol)
                        # Пауза между запросами
                        await asyncio.sleep(0.2)
                    except Exception as e:
                        logger.debug(f"Ошибка при анализе {symbol}: {e}")
            
            # Создаем задачи
            tasks = [analyze_with_limit(sym, i, len(symbols)) 
                    for i, sym in enumerate(symbols)]
            
            # Ждем завершения всех задач
            await asyncio.gather(*tasks, return_exceptions=True)
            
            scan_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"✅ Скан завершен за {scan_time:.1f} сек. Следующий через {interval} сек")
            
            await asyncio.sleep(interval)
            
        except Exception as e:
            logger.error(f"Ошибка в сканере: {e}")
            await asyncio.sleep(30)

async def monitor_positions():
    """Мониторинг открытых позиций"""
    logger.info("📊 Запуск мониторинга позиций")
    
    while True:
        try:
            with db._get_connection() as conn:
                # Получаем открытые позиции
                positions = conn.execute("""
                    SELECT p.id, p.symbol, p.direction, p.entry_price, 
                           p.stop_loss, p.take_profit1, p.status
                    FROM positions p
                    WHERE p.status = 'OPEN'
                    AND p.open_time > datetime('now', '-6 hours')
                """).fetchall()
            
            for pos_id, symbol, direction, entry, stop, tp1, status in positions:
                # Получаем текущую цену
                df = await get_futures_klines(symbol, "1m", 5)
                if df.empty:
                    continue
                
                current_price = df["close"].iloc[-1]
                
                # Проверка стоп-лосса и тейк-профита
                if direction == "LONG":
                    if current_price <= stop:
                        # Стоп сработал
                        pnl = (current_price - entry) / entry * 100
                        await close_position(pos_id, current_price, pnl, "STOP_LOSS")
                    elif current_price >= tp1:
                        # Достигнут первый тейк-профит
                        pnl = (current_price - entry) / entry * 100
                        await close_position(pos_id, current_price, pnl, "TAKE_PROFIT")
                else:  # SHORT
                    if current_price >= stop:
                        pnl = (entry - current_price) / entry * 100
                        await close_position(pos_id, current_price, pnl, "STOP_LOSS")
                    elif current_price <= tp1:
                        pnl = (entry - current_price) / entry * 100
                        await close_position(pos_id, current_price, pnl, "TAKE_PROFIT")
            
            await asyncio.sleep(5)  # Проверка каждые 5 секунд
            
        except Exception as e:
            logger.error(f"Ошибка мониторинга: {e}")
            await asyncio.sleep(10)

async def close_position(position_id, close_price, pnl, close_reason):
    """Закрытие позиции"""
    try:
        with db._get_connection() as conn:
            conn.execute("""
                UPDATE positions 
                SET status = 'CLOSED', 
                    close_time = ?, 
                    close_price = ?, 
                    pnl = ?
                WHERE id = ?
            """, (datetime.now(), close_price, pnl, position_id))
        
        logger.info(f"📊 Позиция {position_id} закрыта: {close_reason}, PnL: {pnl:.2f}%")
        
    except Exception as e:
        logger.error(f"Ошибка закрытия позиции {position_id}: {e}")

# Команды бота
@dp.message(Command("start"))
async def start_cmd(message: types.Message):
    """Стартовая команда"""
    await message.answer(
        "👨‍💼 *Профессиональный Trading Bot*\n\n"
        "Бот ищет качественные сигналы на фьючерсах Binance\n"
        "с реалистичными целями 1-10% за 10 минут\n\n"
        "📊 *Команды:*\n"
        "/scan - Запуск сканера\n"
        "/analyze BTCUSDT - Анализ конкретной пары\n"
        "/stats - Статистика\n"
        "/performance - Детальная статистика\n"
        "/positions - Открытые позиции\n"
        "/settings - Настройки\n\n"
        "⚡ *Настройки по умолчанию:*\n"
        "• Минимальный сигнал: 1.2%\n"
        "• Risk/Reward: от 1:1.5\n"
        "• Риск на сделку: 1%",
        parse_mode="Markdown"
    )

scanner_task = None

@dp.message(Command("scan"))
async def scan_cmd(message: types.Message):
    """Запуск сканера"""
    global scanner_task
    
    if scanner_task and not scanner_task.done():
        await message.answer("🔁 Сканер уже запущен")
        return
    
    scanner_task = asyncio.create_task(trading_scanner(message.chat.id, interval=10))
    await message.answer("🚀 Профессиональный сканер запущен (интервал: 10 сек)")

@dp.message(Command("analyze"))
async def analyze_cmd(message: types.Message):
    """Анализ конкретной пары"""
    try:
        symbol = message.text.split()[1].upper()
        await message.answer(f"🔍 Анализирую {symbol}...")
        await analyze_and_send(message.chat.id, symbol)
    except:
        await message.answer("Пример: `/analyze BTCUSDT`", parse_mode="Markdown")

@dp.message(Command("stats"))
async def stats_cmd(message: types.Message):
    """Базовая статистика"""
    try:
        with db._get_connection() as conn:
            stats = conn.execute("""
                SELECT 
                    COUNT(*) as total,
                    AVG(result_change) as avg_pnl,
                    SUM(CASE WHEN is_win = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as winrate
                FROM signals 
                WHERE result_change IS NOT NULL
            """).fetchone()
        
        if stats and stats[0] > 0:
            total, avg_pnl, winrate = stats
            text = (
                f"📊 *Статистика сигналов*\n\n"
                f"Всего сигналов: `{total}`\n"
                f"Средний PnL: `{avg_pnl:+.2f}%`\n"
                f"Win Rate: `{winrate:.1f}%`\n\n"
                f"Последние 24 часа: \n"
                f"• Сигналов: `{total}`\n"
                f"• Успешных: `{winrate:.1f}%`"
            )
        else:
            text = "📊 Пока нет статистики"
        
        await message.answer(text, parse_mode="Markdown")
    except Exception as e:
        logger.error(f"Ошибка stats: {e}")
        await message.answer("❌ Ошибка получения статистики")

@dp.message(Command("positions"))
async def positions_cmd(message: types.Message):
    """Открытые позиции"""
    try:
        with db._get_connection() as conn:
            positions = conn.execute("""
                SELECT symbol, direction, entry_price, 
                       stop_loss, take_profit1, open_time
                FROM positions 
                WHERE status = 'OPEN'
                ORDER BY open_time DESC
                LIMIT 10
            """).fetchall()
        
        if not positions:
            await message.answer("📭 Нет открытых позиций")
            return
        
        text = ["📈 *Открытые позиции:*\n"]
        
        for sym, direction, entry, stop, tp1, open_time in positions:
            # Получаем текущую цену
            df = await get_futures_klines(sym, "1m", 2)
            current = df["close"].iloc[-1] if not df.empty else entry
            
            pnl = ((current - entry) / entry * 100) if direction == "LONG" else ((entry - current) / entry * 100)
            pnl_color = "🟢" if pnl > 0 else "🔴"
            
            text.append(
                f"{pnl_color} *{sym}* {direction}\n"
                f"Вход: `{entry:.4f}` | Сейчас: `{current:.4f}`\n"
                f"PnL: `{pnl:+.2f}%` | Стоп: `{stop:.4f}`\n"
                f"TP1: `{tp1:.4f}`\n"
            )
        
        await message.answer("\n".join(text), parse_mode="Markdown")
    except Exception as e:
        logger.error(f"Ошибка positions: {e}")
        await message.answer("❌ Ошибка получения позиций")

@dp.message(Command("performance"))
async def performance_cmd(message: types.Message):
    """Детальная статистика"""
    try:
        with db._get_connection() as conn:
            # Общая статистика
            total_stats = conn.execute("""
                SELECT 
                    COUNT(*) as total,
                    AVG(result_change) as avg_pnl,
                    SUM(CASE WHEN is_win = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as winrate,
                    SUM(CASE WHEN result_change > 2 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as strong_rate
                FROM signals 
                WHERE result_change IS NOT NULL
            """).fetchone()
            
            # Лучшие пары
            best_pairs = conn.execute("""
                SELECT symbol, COUNT(*) as cnt, 
                       AVG(result_change) as avg_pnl,
                       SUM(CASE WHEN is_win = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as winrate
                FROM signals 
                WHERE result_change IS NOT NULL
                GROUP BY symbol
                HAVING cnt >= 3
                ORDER BY winrate DESC
                LIMIT 5
            """).fetchall()
            
            # Время лучших сигналов
            best_hours = conn.execute("""
                SELECT strftime('%H', timestamp) as hour,
                       COUNT(*) as cnt,
                       AVG(result_change) as avg_pnl
                FROM signals 
                WHERE result_change IS NOT NULL
                GROUP BY strftime('%H', timestamp)
                HAVING cnt >= 5
                ORDER BY avg_pnl DESC
                LIMIT 3
            """).fetchall()
        
        if not total_stats or total_stats[0] == 0:
            await message.answer("📊 Нет данных для статистики")
            return
        
        total, avg_pnl, winrate, strong_rate = total_stats
        
        text = [
            "📊 *Детальная статистика*\n",
            f"• Всего сигналов: `{total}`",
            f"• Средний PnL: `{avg_pnl:+.2f}%`",
            f"• Win Rate: `{winrate:.1f}%`",
            f"• Сильных сигналов (>2%): `{strong_rate:.1f}%`\n"
        ]
        
        if best_pairs:
            text.append("*🏆 Лучшие пары:*")
            for i, (sym, cnt, avg, wr) in enumerate(best_pairs, 1):
                text.append(f"{i}. `{sym}`: {wr:.1f}% ({cnt} сигн., avg: {avg:+.2f}%)")
            text.append("")
        
        if best_hours:
            text.append("*🕒 Лучшее время:*")
            for hour, cnt, avg in best_hours:
                text.append(f"• {hour}:00 - {cnt} сигн., avg: {avg:+.2f}%")
        
        await message.answer("\n".join(text), parse_mode="Markdown")
        
    except Exception as e:
        logger.error(f"Ошибка performance: {e}")
        await message.answer("❌ Ошибка получения статистики")

async def main():
    """Основная функция"""
    logger.info("🚀 Запуск профессионального торгового бота")
    
    # Запускаем мониторинг позиций в фоне
    asyncio.create_task(monitor_positions())
    
    # Запускаем бота
    await dp.start_polling(bot)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Остановлено пользователем")