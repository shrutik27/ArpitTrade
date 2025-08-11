import requests
import pandas as pd

# Authentication token
enctoken = 'FVZgLiyhDKWcaCe3vDtJN4XpYQOvbKRmbC5D/brx1w94b4wNpb29gRMftAww7u9LGstK79SWh8+OLsYL+gnOW0TRxkLVw7cFUuJUhy7VG13hxG92cZPvaQ=='
header = {
    "Authorization": f"enctoken {enctoken}"
}

# API URL
url = "https://api.kite.trade/instruments"

# Send request
response = requests.get(url, headers=header)

# Check if the response is valid
if response.status_code == 200:
    try:
        # Convert response (CSV) to DataFrame
        from io import StringIO
        data = pd.read_csv(StringIO(response.text))

        # Apply filters for only NSE Equity stocks
        filtered_data = data[
            (data['instrument_type'] == 'EQ') & 
            (data['segment'] == 'NSE') & 
            (data['exchange'] == 'NSE')
        ]

        # Select required columns
        selected_data = filtered_data[['instrument_token', 'name', 'tradingsymbol']]

        # ✅ Nifty 50 Stocks List (Static)
        nifty50_list = [
            "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV",
            "BPCL", "BHARTIARTL", "BRITANNIA", "CIPLA", "COALINDIA", "DIVISLAB", "DRREDDY", "EICHERMOT", "GRASIM",
            "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK",
            "INFY", "ITC", "JSWSTEEL", "KOTAKBANK", "LT", "LTIM", "MARUTI", "M&M", "NESTLEIND", "NTPC", "ONGC",
            "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SUNPHARMA", "TCS", "TATACONSUM", "TATAMOTORS", "TATASTEEL",
            "TECHM", "TITAN", "ULTRACEMCO", "UPL", "WIPRO"
        ]

        # ✅ Filter stocks that belong to Nifty 50
        nifty50_stocks = selected_data[selected_data['tradingsymbol'].isin(nifty50_list)]

        # Save to Excel
        nifty50_stocks.to_excel("nifty50_stocks.xlsx", index=False)

        print("Nifty 50 Excel file saved as 'nifty50_stocks.xlsx'.")

    except Exception as e:
        print("Error processing data:", e)
else:
    print(f"Error: {response.status_code}, {response.text}")
