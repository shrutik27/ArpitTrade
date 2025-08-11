import pandas as pd
import numpy as np
from scipy.optimize import minimize

# ---------------------------
# 1. Indicator Calculations
# ---------------------------
def calculate_indicators(df):
    # RSI (10-period)
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(10).mean()
    avg_loss = loss.rolling(10).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    df['EMA_12'] = df['close'].ewm(span=20, adjust=False).mean()
    df['EMA_26'] = df['close'].ewm(span=200, adjust=False).mean()
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # True Range and ATR (14-period)
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    
    # Directional Movement
    plus_dm = df['high'].diff()
    plus_dm = plus_dm.where((plus_dm > 0) & (plus_dm > df['low'].diff().abs()), 0)
    minus_dm = df['low'].diff()
    minus_dm = (-minus_dm).where((minus_dm < 0) & ((-minus_dm) > df['high'].diff().abs()), 0)
    
    # Smoothed DM and ATR
    atr_ewm = df['ATR'].ewm(alpha=1/14, adjust=False)
    plus_di = 100 * (plus_dm.ewm(alpha=1/14, adjust=False).mean() / df['ATR'])
    minus_di = 100 * (minus_dm.ewm(alpha=1/14, adjust=False).mean() / df['ATR'])
    
    # DX and ADX
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df['ADX'] = dx.ewm(alpha=1/14, adjust=False).mean()
    
    return df

# ---------------------------
# 2. Signal Generation
# ---------------------------
def generate_signals(df, rsi_buy=35, adx_threshold=30):
    df['Buy_Signal'] = (
        (df['RSI'] < rsi_buy) &
        (df['MACD'] > df['Signal']) &
        (df['ADX'] > adx_threshold) &
        (df['close'] > df['close'].rolling(50).mean())
    )
    
    df['Sell_Signal'] = (
        (df['RSI'] > 65) |
        (df['MACD'] < df['Signal'])
    )
    return df

# ---------------------------
# 3. Brokerage & Charges
# ---------------------------
def calculate_charges(buy_price, sell_price, quantity):
    turnover = (buy_price + sell_price) * quantity
    brokerage = min(0.0003 * turnover, 20)
    stt = 0.00025 * sell_price * quantity
    gst = 0.18 * brokerage
    stamp_duty = 0.00015 * buy_price * quantity
    sebi_fees = 10 / 10000000 * turnover
    exchange_txn = 0.0000345 * turnover
    return brokerage + stt + gst + stamp_duty + sebi_fees + exchange_txn

# ---------------------------
# 4. Position Sizing
# ---------------------------
def calculate_position_size(balance, atr, risk_per_trade=0.01):
    if pd.isna(atr) or atr == 0:
        return 0
    dollar_risk = balance * risk_per_trade
    position_size = dollar_risk / (atr * 2.5)  # 2.5 ATR stop-loss buffer
    return int(position_size)

# ---------------------------
# 5. Backtesting Engine
# ---------------------------
def backtest_strategy(df, initial_balance=20000, risk_per_trade=0.01):
    balance = initial_balance
    position = 0
    buy_price = 0
    stop_loss = 0
    take_profit = 0
    total_trades = 0
    successful_trades = 0
    unsuccessful_trades = 0
    profits = []
    daily_returns = []
    
    for i in range(1, len(df)):
        if position == 0:
            # Check for Buy Signal
            if df['Buy_Signal'].iloc[i]:
                atr = df['ATR'].iloc[i]
                position_size = calculate_position_size(balance, atr, risk_per_trade)
                if position_size == 0:
                    continue
                buy_price = df['close'].iloc[i]
                position = position_size
                balance -= buy_price * position
                stop_loss = buy_price - (atr * 2.5)
                take_profit = buy_price + (atr * 3.75)  # 1:1.5 risk-reward
                total_trades += 1
        else:
            current_price = df['close'].iloc[i]
            
            # Update trailing stop loss if price moves favorably
            if current_price > buy_price:
                stop_loss = max(stop_loss, current_price - (df['ATR'].iloc[i] * 2))
            
            # Check stop loss hit
            if current_price <= stop_loss:
                sell_price = current_price
                charges = calculate_charges(buy_price, sell_price, position)
                net_profit = (sell_price - buy_price) * position - charges
                balance += sell_price * position - charges
                unsuccessful_trades += 1
                profits.append(net_profit / (buy_price * position) * 100)
                position = 0
            
            # Check take profit hit
            elif current_price >= take_profit:
                sell_price = current_price
                charges = calculate_charges(buy_price, sell_price, position)
                net_profit = (sell_price - buy_price) * position - charges
                balance += sell_price * position - charges
                if net_profit > 0:
                    successful_trades += 1
                else:
                    unsuccessful_trades += 1
                profits.append(net_profit / (buy_price * position) * 100)
                position = 0
        
        # Track daily returns (approximate)
        daily_returns.append((balance - initial_balance) / initial_balance)
    
    # Calculate performance metrics
    win_rate = (successful_trades / total_trades * 100) if total_trades > 0 else 0
    profit_loss = balance - initial_balance
    sharpe_ratio = (np.mean(profits) / np.std(profits)) * np.sqrt(252) if len(profits) > 1 else 0
    
    return {
        'total_trades': total_trades,
        'successful_trades': successful_trades,
        'unsuccessful_trades': unsuccessful_trades,
        'win_rate': win_rate,
        'net_profit': profit_loss,
        'final_balance': balance,
        'sharpe_ratio': sharpe_ratio,
        'profits': profits,
        'daily_returns': daily_returns
    }

# ---------------------------
# 6. Optional: Parameter Optimization
# ---------------------------
def optimize_parameters(df):
    def objective(params):
        rsi_buy, adx_threshold = params
        df_copy = df.copy()
        df_copy = generate_signals(df_copy, rsi_buy=rsi_buy, adx_threshold=adx_threshold)
        results = backtest_strategy(df_copy)
        # Combine Sharpe and Win Rate for optimization
        score = results['sharpe_ratio'] + (results['win_rate'] / 100)
        # We minimize negative score
        return -score
    
    initial_guess = [35, 30]
    bounds = [(30, 40), (25, 40)]
    result = minimize(objective, initial_guess, bounds=bounds, method='Powell')
    return result.x

# ---------------------------
# 7. Main Execution
# ---------------------------
if __name__ == "__main__":
    # Load your data (make sure columns: timestamp, open, high, low, close, volume exist)
    file_path = "nifty50_data/TATA STEEL.csv"
    df = pd.read_csv(file_path, parse_dates=['timestamp'])
    df.set_index('timestamp', inplace=True)
    
    # Calculate indicators
    df = calculate_indicators(df)
    
    # Optional: Optimize parameters (comment out if you want to use defaults)
    print("Optimizing parameters, please wait...")
    best_rsi_buy, best_adx_threshold = optimize_parameters(df)
    print(f"Optimized RSI Buy Threshold: {best_rsi_buy:.2f}")
    print(f"Optimized ADX Threshold: {best_adx_threshold:.2f}")
    
    # Generate signals with optimized parameters
    df = generate_signals(df, rsi_buy=best_rsi_buy, adx_threshold=best_adx_threshold)
    
    # Run backtest
    results = backtest_strategy(df)
    
    # Print results
    print("\n📊 Backtesting Results:")
    print(f"Total Trades: {results['total_trades']}")
    print(f"Successful Trades: {results['successful_trades']}")
    print(f"Unsuccessful Trades: {results['unsuccessful_trades']}")
    print(f"Win Rate: {results['win_rate']:.2f}%")
    print(f"Net Profit/Loss (After Charges): ₹{results['net_profit']:.2f}")
    print(f"Final Balance: ₹{results['final_balance']:.2f}")
    print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
