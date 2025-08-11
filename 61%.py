import pandas as pd
import numpy as np
from datetime import datetime, time
import warnings
warnings.filterwarnings('ignore')

class SimpleIntradayStrategy:
    def __init__(self):
        # Technical indicator parameters (can be tuned)
        self.fast_ma_period = 10  # Fast Moving Average period
        self.slow_ma_period = 30  # Slow Moving Average period
        self.rsi_period = 14      # RSI period
        self.rsi_overbought = 70  # RSI overbought threshold
        self.rsi_oversold = 30    # RSI oversold threshold
        self.volume_ma_period = 20 # Volume Moving Average period
        
        # Trading parameters
        self.profit_target_pct = 0.0075 # 0.75% profit target
        self.stop_loss_pct = 0.005    # 0.5% stop loss
        self.max_hold_minutes = 90    # Maximum 1.5 hours hold for a 15-min timeframe
        
        # Market hours
        self.market_open = time(9, 30)
        self.market_close = time(15, 15) # Adjusted slightly earlier for 15-min bars

    def sma(self, data, window):
        """Simple Moving Average"""
        return data.rolling(window=window).mean()
    
    def rsi(self, data, window=14):
        """Relative Strength Index"""
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rs = rs.replace([np.inf, -np.inf], np.nan).fillna(0)
        return 100 - (100 / (1 + rs))

    def calculate_technical_indicators(self, df):
        """Calculate essential technical indicators for the rule-based strategy"""
        # Moving Averages
        df['fast_ma'] = self.sma(df['close'], self.fast_ma_period)
        df['slow_ma'] = self.sma(df['close'], self.slow_ma_period)
        
        # RSI
        df['rsi'] = self.rsi(df['close'], self.rsi_period)
        
        # Volume Moving Average
        df['volume_ma'] = self.sma(df['volume'], self.volume_ma_period)
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        df['volume_ratio'] = df['volume_ratio'].replace([np.inf, -np.inf], np.nan).fillna(1)

        # Fill any remaining NaN values after all calculations
        return df.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    def filter_market_hours(self, df):
        """Filter data to market hours only"""
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['time'] = df['timestamp'].dt.time
        return df[(df['time'] >= self.market_open) & (df['time'] <= self.market_close)]

    def generate_signals(self, df):
        """Generate trading signals based on simple rules"""
        df = self.calculate_technical_indicators(df.copy())

        # Initialize signal column
        df['signal'] = 0 # 0 = no signal, 1 = buy signal

        # Rule 1: Golden Cross (Fast MA crosses above Slow MA)
        df['ma_cross_up'] = ((df['fast_ma'].shift(1) < df['slow_ma'].shift(1)) & 
                             (df['fast_ma'] > df['slow_ma'])).astype(int)
        
        # Rule 2: RSI confirmation (not overbought, trending up from oversold)
        # We want RSI to be in a reasonable range, not extremely overbought, and ideally moving up
        df['rsi_confirm'] = ((df['rsi'] > self.rsi_oversold) & 
                             (df['rsi'] < self.rsi_overbought) &
                             (df['rsi'].diff() > 0)).astype(int) # RSI is not oversold/overbought and is increasing

        # Rule 3: Volume confirmation (above average volume)
        df['volume_confirm'] = (df['volume_ratio'] > 1.2).astype(int) # Volume is at least 20% above its MA

        # Combined Buy Signal: All rules must be met
        # Ensure we don't trade in the last 15 minutes of the day to avoid holding overnight
        df['final_signal'] = (
            (df['ma_cross_up'] == 1) & 
            (df['rsi_confirm'] == 1) & 
            (df['volume_confirm'] == 1) &
            (df['timestamp'].dt.time < self.market_close) # Do not generate signals too close to market close
        ).astype(int)
        
        return df

    def backtest_strategy(self, df):
        """Backtest the strategy"""
        df = self.generate_signals(df.copy())
        
        trades = []
        position = None
        
        for i, row in df.iterrows():
            current_time = pd.to_datetime(row['timestamp'])
            
            # Check for entry signal
            if position is None and row['final_signal'] == 1:
                # Ensure entry is within market hours
                if current_time.time() >= self.market_open and current_time.time() < self.market_close:
                    position = {
                        'entry_time': current_time,
                        'entry_price': row['close'],
                        'entry_index': i,
                        'stop_loss': row['close'] * (1 - self.stop_loss_pct),
                        'target': row['close'] * (1 + self.profit_target_pct)
                    }
            
            # Check for exit conditions
            elif position is not None:
                current_price = row['close']
                minutes_held = (current_time - position['entry_time']).total_seconds() / 60
                
                exit_reason = None
                if current_price >= position['target']:
                    exit_reason = 'Target'
                elif current_price <= position['stop_loss']:
                    exit_reason = 'Stop Loss'
                elif minutes_held >= self.max_hold_minutes:
                    exit_reason = 'Time'
                elif current_time.time() >= self.market_close:
                    exit_reason = 'Market Close'
                
                if exit_reason:
                    pnl = (current_price - position['entry_price']) / position['entry_price']
                    
                    trades.append({
                        'entry_time': position['entry_time'],
                        'exit_time': current_time,
                        'entry_price': position['entry_price'],
                        'exit_price': current_price,
                        'pnl': pnl,
                        'exit_reason': exit_reason,
                        'duration_minutes': minutes_held
                    })
                    
                    position = None
        
        # Calculate performance metrics
        if trades:
            trades_df = pd.DataFrame(trades)
            
            total_trades = len(trades_df)
            winning_trades = len(trades_df[trades_df['pnl'] > 0])
            accuracy = winning_trades / total_trades if total_trades > 0 else 0
            
            avg_profit = trades_df['pnl'].mean()
            total_return = trades_df['pnl'].sum()
            
            if trades_df['pnl'].std() > 0:
                sharpe_ratio = avg_profit / trades_df['pnl'].std() * np.sqrt(252 * 6.5 * 60) # Annualized for minutes
            else:
                sharpe_ratio = 0
            
            profitable_trades = trades_df[trades_df['pnl'] >= self.profit_target_pct]
            target_achievement_rate = len(profitable_trades) / total_trades if total_trades > 0 else 0
            
            results = {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'accuracy': accuracy,
                'avg_profit_per_trade': avg_profit,
                'total_return': total_return,
                'sharpe_ratio': sharpe_ratio,
                'target_achievement_rate': target_achievement_rate,
                'avg_duration_minutes': trades_df['duration_minutes'].mean(),
                'trades_detail': trades_df
            }
            
            return results
        else:
            return None

def run_strategy(data_file_path):
    """Main function to run the strategy"""
    # Load data
    print("Loading data...")
    df = pd.read_csv(data_file_path)
    
    # Ensure timestamp is datetime type
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Resample to 15-minute timeframe
    print("Resampling data to 15-minute timeframe...")
    df_resampled = df.set_index('timestamp').resample('15min').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna().reset_index() # Drop NaNs created by resampling gaps and reset index

    if df_resampled.empty:
        print("Resampling resulted in an empty DataFrame. Check data and timeframe.")
        return None, None
    
    # Initialize strategy
    strategy = SimpleIntradayStrategy()
    
    # Filter entire dataset to market hours before splitting to ensure consistency
    df_market_hours = strategy.filter_market_hours(df_resampled.copy()) # Use resampled data
    
    if df_market_hours.empty:
        print("No data available within market hours after filtering.")
        return strategy, None

    # Split data for training and testing (no training for rule-based, but keep split for consistency)
    split_point = int(len(df_market_hours) * 0.7)  # 70% for "training" (data preparation)
    # For a rule-based strategy, train_data is just used to calculate initial indicators
    train_data = df_market_hours[:split_point].copy() 
    test_data = df_market_hours[split_point:].copy()
    
    print(f"Data for indicator calculation (training portion): {len(train_data)} rows")
    print(f"Data for backtesting: {len(test_data)} rows")
    
    # No explicit model training step for a rule-based strategy
    # However, we can run a dummy "train" to ensure indicators are calculated on the training set
    # and to potentially check for any data issues.
    _ = strategy.calculate_technical_indicators(train_data) # Just calculate indicators on train data
    
    # Backtest on test data
    print("\nBacktesting on test data...")
    results = strategy.backtest_strategy(test_data)
    
    if results:
        print(f"\n{'='*50}")
        print("BACKTEST RESULTS")
        print(f"{'='*50}")
        print(f"Total Trades: {results['total_trades']}")
        print(f"Winning Trades: {results['winning_trades']}")
        print(f"Accuracy: {results['accuracy']:.2%}")
        print(f"Average Profit per Trade: {results['avg_profit_per_trade']:.3%}")
        print(f"Total Return: {results['total_return']:.3%}")
        print(f"Sharpe Ratio: {results['sharpe_ratio']:.3f}")
        print(f"Target Achievement Rate: {results['target_achievement_rate']:.2%}")
        print(f"Average Duration: {results['avg_duration_minutes']:.1f} minutes")
        
        # Check if targets are met
        print(f"\n{'='*50}")
        print("TARGET ANALYSIS")
        print(f"{'='*50}")
        print(f"Accuracy Target (60%): {'✓' if results['accuracy'] >= 0.6 else '✗'} ({results['accuracy']:.2%})")
        print(f"Sharpe Ratio Target (1+): {'✓' if results['sharpe_ratio'] >= 1.0 else '✗'} ({results['sharpe_ratio']:.3f})")
        print(f"Min Profit Target (0.75%): {'✓' if results['target_achievement_rate'] >= 0.5 else '✗'} ({results['target_achievement_rate']:.2%})")
        
        return strategy, results
    else:
        print("No trades generated in backtest period")
        return strategy, None

# Example usage
if __name__ == "__main__":
    # Replace with your data file path
    # Make sure you have a CSV file with 'timestamp', 'open', 'high', 'low', 'close', 'volume' columns
    # Example: nifty50_data/Bajaj Finance.csv
    data_file = "nifty50_data/asian paints.csv" 
    strategy, results = run_strategy(data_file)
    
    print("\nStrategy implementation complete!")
    print("\nTo use this strategy:")
    print("1. Ensure you have pandas and numpy installed (`pip install pandas numpy`)")
    print("2. Save your 1-minute OHLCV data in CSV format with columns: `timestamp`, `open`, `high`, `low`, `close`, `volume` (and optionally `oi`, `stock_name`)")
    print("3. Update the `data_file` path in the `if __name__ == '__main__':` section to point to your data.")
    print("4. Run the script to backtest the strategy.")
    print("\nNote: This is a rule-based strategy, so no ML model training is involved. It focuses on generating trades based on clear technical indicator confluence.")

