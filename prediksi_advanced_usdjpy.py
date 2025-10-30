import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class QuantTradingStrategy:
    def __init__(self, pair="USDJPY=X"):
        self.pair = pair
        self.data = None
        self.data_daily = None
        self.features = None
        self.scaler = StandardScaler()
        self.trend_bias = None  # 'BUY_ONLY' or 'SELL_ONLY'
        
    def download_data(self, period="1mo"):
        """Download data forex"""
        print(f"📥 Mengambil data {self.pair} untuk periode {period} (5min interval)...")
        raw_data = yf.download(self.pair, period=period, interval="5m")
        
        # Download data daily untuk SMA 8 filter
        print(f"📥 Mengambil data daily untuk SMA 8 filter...")
        raw_data_daily = yf.download(self.pair, period="3mo", interval="1d")
        
        # Handle MultiIndex columns from yfinance
        if isinstance(raw_data.columns, pd.MultiIndex):
            raw_data.columns = raw_data.columns.droplevel(1)
        
        self.data = raw_data.reset_index()
        
        # Handle daily data
        if isinstance(raw_data_daily.columns, pd.MultiIndex):
            raw_data_daily.columns = raw_data_daily.columns.droplevel(1)
        
        self.data_daily = raw_data_daily.reset_index()
        if 'Adj Close' in self.data_daily.columns and 'Close' not in self.data_daily.columns:
            self.data_daily['Close'] = self.data_daily['Adj Close']
        
        # Calculate SMA 8 on daily data
        self.data_daily['SMA_8'] = self.data_daily['Close'].rolling(window=8).mean()
        
        # Determine trend bias
        current_price_daily = self.data_daily['Close'].iloc[-1]
        sma8_daily = self.data_daily['SMA_8'].iloc[-1]
        
        if current_price_daily > sma8_daily:
            self.trend_bias = 'BUY_ONLY'
            print(f"🟢 TREND FILTER: Harga {current_price_daily:.3f} > SMA8 {sma8_daily:.3f} = FOKUS BUY SAJA")
        else:
            self.trend_bias = 'SELL_ONLY'
            print(f"🔴 TREND FILTER: Harga {current_price_daily:.3f} < SMA8 {sma8_daily:.3f} = FOKUS SELL SAJA")
        
        # Ensure we have the required columns
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close']
        if 'Adj Close' in self.data.columns and 'Close' not in self.data.columns:
            self.data['Close'] = self.data['Adj Close']
        
        print(f"✅ Data 5min berhasil diambil: {len(self.data)} candle")
        print(f"✅ Data daily berhasil diambil: {len(self.data_daily)} hari")
        return self.data
    
    def calculate_fibonacci_levels(self):
        """Calculate Fibonacci retracement levels and multiple S/R zones"""
        df = self.data.copy()
        
        # Get recent swing high and low (last 100 candles)
        recent_data = df.tail(100)
        swing_high = recent_data['High'].max()
        swing_low = recent_data['Low'].min()
        
        # Calculate range
        price_range = swing_high - swing_low
        
        # Fibonacci retracement levels (from low to high for uptrend)
        fib_levels = {
            'Fib_0': swing_low,
            'Fib_236': swing_low + (price_range * 0.236),
            'Fib_382': swing_low + (price_range * 0.382),
            'Fib_50': swing_low + (price_range * 0.5),
            'Fib_618': swing_low + (price_range * 0.618),
            'Fib_786': swing_low + (price_range * 0.786),
            'Fib_100': swing_high
        }
        
        # Golden zone (0.5 - 0.618)
        fib_levels['Golden_Zone_Low'] = fib_levels['Fib_50']
        fib_levels['Golden_Zone_High'] = fib_levels['Fib_618']
        
        # Calculate multiple support levels (swing lows)
        support_levels = df['Low'].rolling(window=20).min().tail(60).nsmallest(3).values
        if len(support_levels) >= 3:
            fib_levels['Support_1'] = support_levels[0]
            fib_levels['Support_2'] = support_levels[1]
            fib_levels['Support_3'] = support_levels[2]
        else:
            fib_levels['Support_1'] = swing_low
            fib_levels['Support_2'] = swing_low
            fib_levels['Support_3'] = swing_low
        
        # Calculate multiple resistance levels (swing highs)
        resistance_levels = df['High'].rolling(window=20).max().tail(60).nlargest(3).values
        if len(resistance_levels) >= 3:
            fib_levels['Resistance_1'] = resistance_levels[0]
            fib_levels['Resistance_2'] = resistance_levels[1]
            fib_levels['Resistance_3'] = resistance_levels[2]
        else:
            fib_levels['Resistance_1'] = swing_high
            fib_levels['Resistance_2'] = swing_high
            fib_levels['Resistance_3'] = swing_high
        
        return fib_levels
    
    def calculate_technical_indicators(self):
        """Hitung indikator teknikal seperti strategi Renaissance Technologies"""
        df = self.data.copy()
        
        # 1. Moving Averages (Multiple timeframes)
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        # 2. Exponential Moving Averages
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # 3. MACD (Moving Average Convergence Divergence)
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
        
        # 4. RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # 5. Bollinger Bands
        df['BB_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
        df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
        df['BB_width'] = df['BB_upper'] - df['BB_lower']
        df['BB_position'] = (df['Close'] - df['BB_lower']) / df['BB_width']
        
        # 6. Stochastic Oscillator
        low_14 = df['Low'].rolling(window=14).min()
        high_14 = df['High'].rolling(window=14).max()
        df['Stoch_K'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14))
        df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
        
        # 7. Average True Range (ATR) - Volatility
        df['TR'] = np.maximum(df['High'] - df['Low'],
                             np.maximum(abs(df['High'] - df['Close'].shift(1)),
                                       abs(df['Low'] - df['Close'].shift(1))))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        
        # 8. Price Rate of Change
        df['ROC_5'] = ((df['Close'] - df['Close'].shift(5)) / df['Close'].shift(5)) * 100
        df['ROC_10'] = ((df['Close'] - df['Close'].shift(10)) / df['Close'].shift(10)) * 100
        
        # 9. Williams %R
        df['Williams_R'] = -100 * ((high_14 - df['Close']) / (high_14 - low_14))
        
        # 10. Volume indicators (jika ada)
        if 'Volume' in df.columns:
            df['Volume_MA'] = df['Volume'].rolling(window=10).mean()
            df['Volume_ratio'] = df['Volume'] / df['Volume_MA']
        
        # 11. Price patterns and momentum
        df['Price_change_1d'] = df['Close'].pct_change(1)
        df['Price_change_3d'] = df['Close'].pct_change(3)
        df['Price_change_5d'] = df['Close'].pct_change(5)
        
        # 12. Volatility measures
        df['Volatility_5d'] = df['Price_change_1d'].rolling(window=5).std()
        df['Volatility_10d'] = df['Price_change_1d'].rolling(window=10).std()
        
        # 13. Support/Resistance levels
        df['Resistance'] = df['High'].rolling(window=20).max()
        df['Support'] = df['Low'].rolling(window=20).min()
        df['Price_position'] = (df['Close'] - df['Support']) / (df['Resistance'] - df['Support'])
        
        self.data = df
        return df
    
    def create_features(self):
        """Buat feature matrix untuk machine learning"""
        feature_columns = [
            'MA_5', 'MA_10', 'MA_20', 'MA_50',
            'EMA_12', 'EMA_26', 'MACD', 'MACD_signal', 'MACD_histogram',
            'RSI', 'BB_position', 'BB_width',
            'Stoch_K', 'Stoch_D', 'ATR',
            'ROC_5', 'ROC_10', 'Williams_R',
            'Price_change_1d', 'Price_change_3d', 'Price_change_5d',
            'Volatility_5d', 'Volatility_10d', 'Price_position'
        ]
        
        # Tambah volume jika ada
        if 'Volume_ratio' in self.data.columns:
            feature_columns.append('Volume_ratio')
        
        # Buat target variable untuk trading intraday (5 menit ke depan)
        self.data['Target_1period'] = self.data['Close'].shift(-1)  # 5 menit ke depan
        self.data['Target_12periods'] = self.data['Close'].shift(-12)  # 1 jam ke depan (12 x 5min)
        self.data['Target_72periods'] = self.data['Close'].shift(-72)  # 6 jam ke depan (72 x 5min)
        
        # Buat classification target (naik/turun)
        self.data['Direction_1period'] = (self.data['Target_1period'] > self.data['Close']).astype(int)
        self.data['Direction_12periods'] = (self.data['Target_12periods'] > self.data['Close']).astype(int)
        self.data['Direction_72periods'] = (self.data['Target_72periods'] > self.data['Close']).astype(int)
        
        # Filter features yang ada
        available_features = [col for col in feature_columns if col in self.data.columns]
        self.features = self.data[available_features].copy()
        
        return self.features
    
    def train_models(self):
        """Train multiple models untuk ensemble prediction"""
        print("🤖 Training AI models...")
        
        # Prepare data (menggunakan target 1 jam ke depan untuk intraday)
        X = self.features.dropna()
        y_price = self.data.loc[X.index, 'Target_12periods'].dropna()
        
        # Align indices
        common_idx = X.index.intersection(y_price.index)
        X = X.loc[common_idx]
        y_price = y_price.loc[common_idx]
        
        if len(X) < 20:
            print("❌ Data tidak cukup untuk training!")
            # Create dummy models for fallback
            self.trained_models = {}
            return False
        
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y_price[:split_idx], y_price[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train multiple models
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'LinearRegression': LinearRegression()
        }
        
        self.trained_models = {}
        self.model_scores = {}
        
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train_scaled, y_train)
            
            # Predict and evaluate
            y_pred = model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            
            self.trained_models[name] = model
            self.model_scores[name] = {'MSE': mse, 'MAE': mae}
            
            print(f"{name} - MSE: {mse:.6f}, MAE: {mae:.6f}")
        
        return self.trained_models
    
    def predict_next_week(self):
        """Prediksi harga 1 jam ke depan"""
        if not hasattr(self, 'trained_models') or not self.trained_models:
            print("❌ Model belum di-train atau tidak ada data cukup!")
            # Return simple prediction based on technical indicators
            current_price = self.data['Close'].iloc[-1]
            rsi = self.data['RSI'].iloc[-1]
            macd = self.data['MACD'].iloc[-1]
            
            # Simple prediction based on indicators
            if rsi < 30 and macd > 0:
                change_pct = 1.0  # Bullish
            elif rsi > 70 and macd < 0:
                change_pct = -1.0  # Bearish
            else:
                change_pct = 0.1  # Neutral
            
            ensemble_price = current_price * (1 + change_pct / 100)
            
            return {
                'current_price': current_price,
                'ensemble_prediction': ensemble_price,
                'ensemble_change_pct': change_pct,
                'individual_predictions': {}
            }
        
        # Ambil data terakhir
        latest_features = self.features.iloc[-1:].dropna(axis=1)
        latest_scaled = self.scaler.transform(latest_features)
        
        predictions = {}
        current_price = self.data['Close'].iloc[-1]
        
        print(f"\n🔮 PREDIKSI HARGA {self.pair} - 1 JAM KE DEPAN")
        print(f"Harga sekarang: {current_price:.3f}")
        print("="*50)
        
        for name, model in self.trained_models.items():
            pred_price = model.predict(latest_scaled)[0]
            change_pct = ((pred_price - current_price) / current_price) * 100
            predictions[name] = {
                'price': pred_price,
                'change_pct': change_pct
            }
            
            direction = "📈 NAIK" if change_pct > 0 else "📉 TURUN"
            print(f"{name:15} | {pred_price:.3f} | {change_pct:+.2f}% | {direction}")
        
        # Ensemble prediction (rata-rata weighted)
        weights = {'RandomForest': 0.4, 'GradientBoosting': 0.4, 'LinearRegression': 0.2}
        ensemble_price = sum(predictions[model]['price'] * weights[model] 
                           for model in predictions.keys())
        ensemble_change = ((ensemble_price - current_price) / current_price) * 100
        
        print(f"{'GABUNGAN':15} | {ensemble_price:.3f} | {ensemble_change:+.2f}% | {'📈 NAIK' if ensemble_change > 0 else '📉 TURUN'}")
        
        return {
            'current_price': current_price,
            'ensemble_prediction': ensemble_price,
            'ensemble_change_pct': ensemble_change,
            'individual_predictions': predictions
        }
    
    def calculate_entry_points(self):
        """Hitung entry points optimal berdasarkan support/resistance dan volatility"""
        current_price = self.data['Close'].iloc[-1]
        atr = self.data['ATR'].iloc[-1]
        bb_upper = self.data['BB_upper'].iloc[-1]
        bb_lower = self.data['BB_lower'].iloc[-1]
        support = self.data['Support'].iloc[-1]
        resistance = self.data['Resistance'].iloc[-1]
        rsi = self.data['RSI'].iloc[-1]
        
        print(f"\n💡 ANALISIS KAPAN MASUK TRADING")
        print("="*50)
        print(f"Harga Sekarang: {current_price:.3f}")
        print(f"Volatilitas (Goyang Harga): {atr:.3f}")
        print(f"RSI (Sinyal Jenuh): {rsi:.1f}")
        print(f"Level Bawah (Support): {support:.3f}")
        print(f"Level Atas (Resistance): {resistance:.3f}")
        print(f"Batas Bawah BB: {bb_lower:.3f}")
        print(f"Batas Atas BB: {bb_upper:.3f}")
        
        # Entry points strategy
        entry_points = {}
        
        # Long Entry (Buy)
        if rsi < 40:  # Oversold
            long_entry = max(bb_lower, support) + (atr * 0.5)
            long_sl = long_entry - (atr * 1.5)
            long_tp = long_entry + (atr * 2.5)
            
            entry_points['LONG'] = {
                'entry': long_entry,
                'stop_loss': long_sl,
                'take_profit': long_tp,
                'risk_reward': 2.5/1.5,
                'confidence': 'HIGH' if rsi < 30 else 'MEDIUM'
            }
        
        # Short Entry (Sell)
        if rsi > 60:  # Overbought
            short_entry = min(bb_upper, resistance) - (atr * 0.5)
            short_sl = short_entry + (atr * 1.5)
            short_tp = short_entry - (atr * 2.5)
            
            entry_points['SHORT'] = {
                'entry': short_entry,
                'stop_loss': short_sl,
                'take_profit': short_tp,
                'risk_reward': 2.5/1.5,
                'confidence': 'HIGH' if rsi > 70 else 'MEDIUM'
            }
        
        # Breakout strategy
        if current_price > resistance * 1.001:  # Breakout ke atas
            breakout_entry = resistance + (atr * 0.3)
            breakout_sl = resistance - (atr * 0.8)
            breakout_tp = breakout_entry + (atr * 2.0)
            
            entry_points['BREAKOUT_LONG'] = {
                'entry': breakout_entry,
                'stop_loss': breakout_sl,
                'take_profit': breakout_tp,
                'risk_reward': 2.0/1.1,
                'confidence': 'MEDIUM'
            }
        
        if current_price < support * 0.999:  # Breakdown ke bawah
            breakdown_entry = support - (atr * 0.3)
            breakdown_sl = support + (atr * 0.8)
            breakdown_tp = breakdown_entry - (atr * 2.0)
            
            entry_points['BREAKOUT_SHORT'] = {
                'entry': breakdown_entry,
                'stop_loss': breakdown_sl,
                'take_profit': breakdown_tp,
                'risk_reward': 2.0/1.1,
                'confidence': 'MEDIUM'
            }
        
        # Print entry points
        strategy_names = {
            'LONG': 'BELI (BUY)',
            'SHORT': 'JUAL (SELL)', 
            'BREAKOUT_LONG': 'BELI BREAKOUT',
            'BREAKOUT_SHORT': 'JUAL BREAKDOWN'
        }
        
        for strategy, details in entry_points.items():
            strategy_indo = strategy_names.get(strategy, strategy)
            print(f"\n🎯 STRATEGI {strategy_indo}:")
            print(f"   Masuk di harga: {details['entry']:.3f}")
            print(f"   Cut Loss di: {details['stop_loss']:.3f}")
            print(f"   Ambil Profit di: {details['take_profit']:.3f}")
            print(f"   Perbandingan Risk:Reward = 1:{details['risk_reward']:.1f}")
            
            confidence_indo = 'TINGGI' if details['confidence'] == 'HIGH' else 'SEDANG'
            print(f"   Tingkat Keyakinan: {confidence_indo}")
        
        return entry_points
    
    def generate_trading_report(self):
        """Generate comprehensive trading report"""
        prediction = self.predict_next_week()
        entry_points = self.calculate_entry_points()
        
        # Check if prediction is valid
        if prediction is None:
            print("❌ Error: Unable to generate prediction. Need more data.")
            return None
        
        # Technical Analysis Summary
        current_data = self.data.iloc[-1]
        rsi = current_data['RSI']
        macd = current_data['MACD']
        bb_position = current_data['BB_position']
        
        print(f"\n📊 RINGKASAN KONDISI PASAR")
        print("="*50)
        
        # RSI Analysis
        if rsi < 30:
            rsi_signal = "🟢 HARGA MURAH BANGET - Bagus buat BELI"
        elif rsi < 50:
            rsi_signal = "🟡 Agak turun tapi mulai bagus"
        elif rsi < 70:
            rsi_signal = "🟡 Naik tapi belum kemahalan"
        else:
            rsi_signal = "🔴 HARGA MAHAL BANGET - Bagus buat JUAL"
        
        print(f"RSI ({rsi:.1f}): {rsi_signal}")
        
        # MACD Analysis
        macd_signal = "🟢 Momentum naik bagus" if macd > 0 else "🔴 Momentum turun"
        print(f"MACD ({macd:.5f}): {macd_signal}")
        
        # Bollinger Bands
        if bb_position < 0.2:
            bb_signal = "🟢 Harga di bawah banget - Siap naik"
        elif bb_position > 0.8:
            bb_signal = "🔴 Harga di atas banget - Siap turun"
        else:
            bb_signal = "🟡 Harga di tengah - Tunggu sinyal dulu"
        
        print(f"Posisi Harga ({bb_position:.2f}): {bb_signal}")
        
        # Overall recommendation with specific entry points
        print(f"\n🎯 SARAN TRADING HARI INI:")
        if prediction['ensemble_change_pct'] > 0:
            print(f"📈 BAGUS BUAT BELI - Kemungkinan untung: {prediction['ensemble_change_pct']:+.2f}%")
        else:
            print(f"📉 BAGUS BUAT JUAL - Kemungkinan untung: {prediction['ensemble_change_pct']:+.2f}%")
        
        # Detailed Entry Recommendations
        self.print_detailed_entry_recommendations(entry_points, prediction, current_data)
        
        # Risk Management
        print(f"\n⚠️ ATURAN BIAR GAK RUGI BESAR:")
        print(f"- Jangan risiko lebih dari 1% modal per trading")
        print(f"- Sesuaikan lot sama volatilitas pasar")
        print(f"- WAJIB pasang stop loss sebelum masuk")
        print(f"- Selalu cek kalender ekonomi buat hindari berita penting")
        
        return {
            'prediction': prediction,
            'entry_points': entry_points,
            'technical_summary': {
                'rsi': rsi,
                'macd': macd,
                'bb_position': bb_position
            }
        }
    
    def print_detailed_entry_recommendations(self, entry_points, prediction, current_data):
        """Print detailed buy/sell entry recommendations with Fibonacci levels"""
        current_price = self.data['Close'].iloc[-1]
        atr = self.data['ATR'].iloc[-1]
        support_level = self.data['Support'].iloc[-1]
        resistance_level = self.data['Resistance'].iloc[-1]
        
        # Calculate Fibonacci levels
        fib_levels = self.calculate_fibonacci_levels()
        
        print(f"\n💡 PANDUAN TRADING LENGKAP (DENGAN FIBONACCI):")
        print("="*55)
        
        # Display Fibonacci levels (JPY format .3f)
        print(f"\n📊 FIBONACCI RETRACEMENT LEVELS:")
        print(f"   • Fib 100%: {fib_levels['Fib_100']:.3f} (Swing High)")
        print(f"   • Fib 78.6%: {fib_levels['Fib_786']:.3f}")
        print(f"   • Fib 61.8%: {fib_levels['Fib_618']:.3f} 🌟 GOLDEN ZONE")
        print(f"   • Fib 50%: {fib_levels['Fib_50']:.3f} 🌟 GOLDEN ZONE")
        print(f"   • Fib 38.2%: {fib_levels['Fib_382']:.3f}")
        print(f"   • Fib 23.6%: {fib_levels['Fib_236']:.3f}")
        print(f"   • Fib 0%: {fib_levels['Fib_0']:.3f} (Swing Low)")
        
        print(f"\n📍 SUPPORT & RESISTANCE ZONES:")
        print(f"   RESISTANCES:")
        print(f"      • R1: {fib_levels['Resistance_1']:.3f} (Terkuat)")
        print(f"      • R2: {fib_levels['Resistance_2']:.3f}")
        print(f"      • R3: {fib_levels['Resistance_3']:.3f}")
        print(f"   SUPPORTS:")
        print(f"      • S1: {fib_levels['Support_1']:.3f} (Terkuat)")
        print(f"      • S2: {fib_levels['Support_2']:.3f}")
        print(f"      • S3: {fib_levels['Support_3']:.3f}")
        
        # Apply trend filter
        if self.trend_bias == 'BUY_ONLY':
            print(f"\n🟢 TREND FILTER: HANYA FOKUS BUY - Harga di atas SMA 8 daily")
            print(f"❌ SELL/SHORT DISABLED - Melawan trend utama")
            
            # BULLISH ENTRY RECOMMENDATION with Fibonacci
            print(f"\n📈 STRATEGI BELI (BUY) - DIREKOMENDASIKAN:")
            print(f"   🎯 ENTRY TERBAIK (Golden Zone):")
            print(f"      • Fib 61.8%: {fib_levels['Fib_618']:.3f} (Entry utama)")
            print(f"      • Fib 50%: {fib_levels['Fib_50']:.3f} (Entry alternatif)")
            print(f"   📍 ENTRY SUPPORT ZONES:")
            print(f"      • Support 1: {fib_levels['Support_1']:.3f} (Rekomendasi tinggi)")
            print(f"      • Support 2: {fib_levels['Support_2']:.3f}")
            print(f"      • Support 3: {fib_levels['Support_3']:.3f}")
            print(f"   🛑 Cut Loss: Di bawah {fib_levels['Support_1']:.3f}")
            print(f"   🎉 Take Profit:")
            print(f"      • TP1: {fib_levels['Resistance_2']:.3f} (tutup 50%)")
            print(f"      • TP2: {fib_levels['Resistance_1']:.3f} (tutup sisanya)")
            
            # Calculate risk/reward for BUY with Fibonacci
            entry_price = fib_levels['Fib_618']  # Golden zone entry
            stop_loss = fib_levels['Support_1'] - (atr * 0.5)
            take_profit = fib_levels['Resistance_1']
            risk = entry_price - stop_loss
            reward = take_profit - entry_price
            rr_ratio = reward / risk if risk > 0 else 0
            
            print(f"   📊 Perbandingan Risk vs Reward: 1:{rr_ratio:.1f}")
            print(f"   📏 Jarak Risiko: {risk * 100:.0f} pips")
            
            # Entry conditions with Fibonacci
            print(f"   ✅ Beli KALAU:")
            print(f"      • Harga pullback ke Golden Zone (Fib 0.5-0.618)")
            print(f"      • Harga reaksi di Support 1, 2, atau 3")
            print(f"      • RSI naik dari {current_data['RSI']:.1f} ke atas 45")
            print(f"      • MACD mulai naik")
            print(f"      • Muncul bullish candlestick pattern")
            
            print(f"\n" + "-"*55)
            print(f"📉 STRATEGI JUAL (SELL) - TIDAK DIREKOMENDASIKAN:")
            print(f"   ❌ SKIP - Melawan trend daily")
            
        elif self.trend_bias == 'SELL_ONLY':
            print(f"\n🔴 TREND FILTER: HANYA FOKUS SELL - Harga di bawah SMA 8 daily")
            print(f"❌ BUY/LONG DISABLED - Melawan trend utama")
            
            print(f"\n📈 STRATEGI BELI (BUY) - TIDAK DIREKOMENDASIKAN:")
            print(f"   ❌ SKIP - Melawan trend daily")
            
            print(f"\n" + "-"*55)
            # BEARISH ENTRY RECOMMENDATION with Fibonacci
            print(f"📉 STRATEGI JUAL (SELL) - DIREKOMENDASIKAN:")
            print(f"   🎯 ENTRY TERBAIK (Golden Zone):")
            print(f"      • Fib 61.8%: {fib_levels['Fib_618']:.3f} (Entry utama)")
            print(f"      • Fib 50%: {fib_levels['Fib_50']:.3f} (Entry alternatif)")
            print(f"   📍 ENTRY RESISTANCE ZONES:")
            print(f"      • Resistance 1: {fib_levels['Resistance_1']:.3f} (Rekomendasi tinggi)")
            print(f"      • Resistance 2: {fib_levels['Resistance_2']:.3f}")
            print(f"      • Resistance 3: {fib_levels['Resistance_3']:.3f}")
            print(f"   🛑 Cut Loss: Di atas {fib_levels['Resistance_1']:.3f}")
            print(f"   🎉 Take Profit:")
            print(f"      • TP1: {fib_levels['Support_2']:.3f} (tutup 50%)")
            print(f"      • TP2: {fib_levels['Support_1']:.3f} (tutup sisanya)")
        
            # Calculate risk/reward for SELL with Fibonacci
            entry_price_short = fib_levels['Fib_618']  # Golden zone entry
            stop_loss_short = fib_levels['Resistance_1'] + (atr * 0.5)
            take_profit_short = fib_levels['Support_1']
            risk_short = stop_loss_short - entry_price_short
            reward_short = entry_price_short - take_profit_short
            rr_ratio_short = reward_short / risk_short if risk_short > 0 else 0
            
            print(f"   📊 Perbandingan Risk vs Reward: 1:{rr_ratio_short:.1f}")
            print(f"   📏 Jarak Risiko: {risk_short * 100:.0f} pips")
            
            # Entry conditions with Fibonacci
            print(f"   ✅ Jual KALAU:")
            print(f"      • Harga pullback ke Golden Zone (Fib 0.5-0.618)")
            print(f"      • Harga reaksi di Resistance 1, 2, atau 3")
            print(f"      • RSI turun dari {current_data['RSI']:.1f} ke bawah 55")
            print(f"      • MACD mulai turun")
            print(f"      • Muncul bearish candlestick pattern")
        
        else:
            # No trend bias - show both strategies with Fibonacci
            print(f"\n📈 STRATEGI BELI (BUY):")
            print(f"   🎯 Masuk Beli di Golden Zone: Fib 61.8% ({fib_levels['Fib_618']:.3f}) atau Fib 50% ({fib_levels['Fib_50']:.3f})")
            print(f"   📍 ENTRY SUPPORT ZONES:")
            print(f"      • Support 1: {fib_levels['Support_1']:.3f} (Rekomendasi tinggi)")
            print(f"      • Support 2: {fib_levels['Support_2']:.3f}")
            print(f"      • Support 3: {fib_levels['Support_3']:.3f}")
            print(f"   🛑 Cut Loss: Di bawah {fib_levels['Support_1']:.3f}")
            print(f"   🎉 Take Profit:")
            print(f"      • TP1: {fib_levels['Resistance_2']:.3f} (tutup 50%)")
            print(f"      • TP2: {fib_levels['Resistance_1']:.3f} (tutup sisanya)")
            
            # Calculate risk/reward for BUY with Fibonacci
            if self.trend_bias == 'BUY_ONLY' or self.trend_bias is None:
                entry_price = fib_levels['Fib_618']  # Golden zone entry
                stop_loss = fib_levels['Support_1'] - (atr * 0.5)
                take_profit = fib_levels['Resistance_1']
                risk = entry_price - stop_loss
                reward = take_profit - entry_price
                rr_ratio = reward / risk if risk > 0 else 0
                
                print(f"   📊 Perbandingan Risk vs Reward: 1:{rr_ratio:.1f}")
                print(f"   📏 Jarak Risiko: {risk * 100:.0f} pips")
                
                # Entry conditions with Fibonacci
                print(f"   ✅ Beli KALAU:")
                print(f"      • Harga pullback ke Golden Zone (Fib 0.5-0.618)")
                print(f"      • Harga reaksi di Support 1, 2, atau 3")
                print(f"      • RSI naik dari {current_data['RSI']:.1f} ke atas 45")
                print(f"      • MACD mulai naik")
                print(f"      • Muncul bullish candlestick pattern")
        
            print(f"\n" + "-"*55)
            
            print(f"📉 STRATEGI JUAL (SELL):")
            print(f"   🎯 Masuk Jual di Golden Zone: Fib 61.8% ({fib_levels['Fib_618']:.3f}) atau Fib 50% ({fib_levels['Fib_50']:.3f})")
            print(f"   📍 ENTRY RESISTANCE ZONES:")
            print(f"      • Resistance 1: {fib_levels['Resistance_1']:.3f} (Rekomendasi tinggi)")
            print(f"      • Resistance 2: {fib_levels['Resistance_2']:.3f}")
            print(f"      • Resistance 3: {fib_levels['Resistance_3']:.3f}")
            print(f"   🛑 Cut Loss: Di atas {fib_levels['Resistance_1']:.3f}")
            print(f"   🎉 Take Profit:")
            print(f"      • TP1: {fib_levels['Support_2']:.3f} (tutup 50%)")
            print(f"      • TP2: {fib_levels['Support_1']:.3f} (tutup sisanya)")
        
            # Calculate risk/reward for SELL with Fibonacci
            if self.trend_bias == 'SELL_ONLY' or self.trend_bias is None:
                entry_price_short = fib_levels['Fib_618']  # Golden zone entry
                stop_loss_short = fib_levels['Resistance_1'] + (atr * 0.5)
                take_profit_short = fib_levels['Support_1']
                risk_short = stop_loss_short - entry_price_short
                reward_short = entry_price_short - take_profit_short
                rr_ratio_short = reward_short / risk_short if risk_short > 0 else 0
                
                print(f"   📊 Perbandingan Risk vs Reward: 1:{rr_ratio_short:.1f}")
                print(f"   📏 Jarak Risiko: {risk_short * 100:.0f} pips")
                
                # Entry conditions with Fibonacci
                print(f"   ✅ Jual KALAU:")
                print(f"      • Harga pullback ke Golden Zone (Fib 0.5-0.618)")
                print(f"      • Harga reaksi di Resistance 1, 2, atau 3")
                print(f"      • RSI turun dari {current_data['RSI']:.1f} ke bawah 55")
                print(f"      • MACD mulai turun")
                print(f"      • Muncul bearish candlestick pattern")
        
        # Market timing recommendation with trend filter and Fibonacci
        print(f"\n⏰ WAKTU TERBAIK TRADING (DENGAN FILTER SMA 8 & FIBONACCI):")
        
        if self.trend_bias == 'BUY_ONLY':
            print(f"🟢 TREND DAILY: HANYA FOKUS BUY")
            print(f"📊 FILTER: Harga di atas SMA 8 daily = Trend naik")
            if prediction['ensemble_change_pct'] > 0.02:
                print(f"   ✅ SANGAT BAGUS BUAT BELI - AI juga bilang naik!")
                print(f"   📅 Tunggu pullback ke Golden Zone (Fib 50%-61.8%)")
                print(f"      • Entry 1: {fib_levels['Fib_618']:.3f}")
                print(f"      • Entry 2: {fib_levels['Fib_50']:.3f}")
            elif prediction['ensemble_change_pct'] < -0.02:
                print(f"   ⚠️  AI bilang turun, TAPI trend daily naik")
                print(f"   📅 Tunggu pullback dalam ke Support Zone")
                print(f"      • Support 1: {fib_levels['Support_1']:.3f}")
                print(f"      • Support 2: {fib_levels['Support_2']:.3f}")
                print(f"   💡 Ini bisa jadi peluang buy yang bagus!")
            else:
                print(f"   🟡 AI netral - Tetap fokus BUY saja")
                print(f"   📅 Buy dekat Support atau Golden Zone")
                print(f"      • Golden Zone: {fib_levels['Fib_618']:.3f} - {fib_levels['Fib_50']:.3f}")
            print(f"   ❌ JANGAN SELL - Melawan trend utama")
            
        elif self.trend_bias == 'SELL_ONLY':
            print(f"🔴 TREND DAILY: HANYA FOKUS SELL")
            print(f"📊 FILTER: Harga di bawah SMA 8 daily = Trend turun") 
            if prediction['ensemble_change_pct'] < -0.02:
                print(f"   ✅ SANGAT BAGUS BUAT JUAL - AI juga bilang turun!")
                print(f"   📅 Tunggu bounce ke Golden Zone (Fib 50%-61.8%)")
                print(f"      • Entry 1: {fib_levels['Fib_618']:.3f}")
                print(f"      • Entry 2: {fib_levels['Fib_50']:.3f}")
            elif prediction['ensemble_change_pct'] > 0.02:
                print(f"   ⚠️  AI bilang naik, TAPI trend daily turun")
                print(f"   📅 Tunggu bounce ke Resistance Zone")
                print(f"      • Resistance 1: {fib_levels['Resistance_1']:.3f}")
                print(f"      • Resistance 2: {fib_levels['Resistance_2']:.3f}")
                print(f"   💡 Ini bisa jadi peluang sell yang bagus!")
            else:
                print(f"   🟡 AI netral - Tetap fokus SELL saja")
                print(f"   📅 Sell dekat Resistance atau Golden Zone")
                print(f"      • Golden Zone: {fib_levels['Fib_618']:.3f} - {fib_levels['Fib_50']:.3f}")
            print(f"   ❌ JANGAN BUY - Melawan trend utama")
            
        print(f"   ⏱️  Hold time intraday: 30-60 menit")
        
        # Position sizing recommendation for intraday with trend filter
        print(f"\n💰 BERAPA LOT YANG AMAN:")
        print(f"   📊 Kalau modal $10,000:")
        print(f"      • Risiko per trading: $100 (biar aman karena sering trading)")
        
        if self.trend_bias == 'BUY_ONLY':
            if 'risk' in locals():  # Only show if buy is recommended
                print(f"      • BUY lot size: {100 / (risk * 1000):.2f} lots ✅")
            print(f"      • SELL lot size: TIDAK BOLEH ❌")
        elif self.trend_bias == 'SELL_ONLY': 
            print(f"      • BUY lot size: TIDAK BOLEH ❌")
            if 'risk_short' in locals():  # Only show if sell is recommended
                print(f"      • SELL lot size: {100 / (risk_short * 1000):.2f} lots ✅")
        else:
            # Normal case when no trend filter
            if 'risk' in locals():
                print(f"      • BUY lot size: {100 / (risk * 1000):.2f} lots")
            if 'risk_short' in locals():
                print(f"      • SELL lot size: {100 / (risk_short * 1000):.2f} lots")
        
        print(f"   ⚠️  Sesuaikan sama modal kamu ya!")
        
        # Intraday specific tips
        print(f"\n🕐 TIPS TRADING INTRADAY USDJPY:")
        print(f"   • Jam terbaik: 15:00-19:00 WIB & 20:00-24:00 WIB")
        print(f"   • Jangan trading saat ada berita penting (BOJ, Fed)")
        print(f"   • Stop loss ketat (10-20 pips untuk JPY)")
        print(f"   • Ambil profit cepat (20-50 pips untuk JPY)")
        print(f"   • Maksimal 3-5 kali trading per hari")
        print(f"   • Tutup semua posisi sebelum berita besar")
        print(f"   • Perhatikan carry trade sentiment")
        
        print("="*55)

# Main execution
def main():
    print("🚀 SISTEM PREDIKSI FOREX CANGGIH")
    print("Analisis AI untuk Trading USDJPY Intraday")
    print("="*60)
    
    # Initialize strategy for USDJPY
    strategy = QuantTradingStrategy("USDJPY=X")
    
    # Download and process data (1 bulan data 5 menit = ~8640 data points)
    strategy.download_data("1mo")
    strategy.calculate_technical_indicators()
    strategy.create_features()
    
    # Train models
    strategy.train_models()
    
    # Generate complete report
    report = strategy.generate_trading_report()
    
    # Save data
    import os
    if not os.path.exists("data"):
        os.makedirs("data")
    
    strategy.data.to_csv("data/USDJPY_analysis.csv", index=False)
    print(f"\n💾 Data analysis saved to: data/USDJPY_analysis.csv")

if __name__ == "__main__":
    main()