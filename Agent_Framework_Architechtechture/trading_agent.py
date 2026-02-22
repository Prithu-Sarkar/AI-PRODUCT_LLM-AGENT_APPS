"""
10c - AI Trading Agent
An intelligent trading agent that:
  1. Fetches market data (mock/real)
  2. Performs technical analysis
  3. Generates trading signals using LLM reasoning
  4. Manages risk and position sizing
  5. Executes and logs trades (paper trading)

⚠️  DISCLAIMER: This is for EDUCATIONAL purposes only.
    Not financial advice. Do not use with real money without proper testing.

Supports: OpenAI (paid) | Groq (open source)
"""

import os
import json
import random
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from typing import List, Optional
from openai import OpenAI
from groq import Groq


# ── Data Structures ───────────────────────────────────────────────────────────
@dataclass
class OHLCV:
    """Open, High, Low, Close, Volume data point."""
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass
class TechnicalIndicators:
    sma_20: float
    sma_50: float
    rsi: float          # 0-100
    macd: float
    macd_signal: float
    bollinger_upper: float
    bollinger_lower: float
    volume_avg: float


@dataclass
class TradeSignal:
    action: str         # 'BUY' | 'SELL' | 'HOLD'
    confidence: float   # 0-1
    reasoning: str
    risk_level: str     # 'LOW' | 'MEDIUM' | 'HIGH'
    suggested_size: float  # % of portfolio


@dataclass
class Trade:
    symbol: str
    action: str
    price: float
    quantity: float
    timestamp: str
    reasoning: str
    pnl: float = 0.0


@dataclass
class Portfolio:
    cash: float = 100_000.0
    positions: dict = field(default_factory=dict)  # {symbol: {qty, avg_price}}
    trades: List[Trade] = field(default_factory=list)

    @property
    def total_value(self) -> float:
        return self.cash  # Simplified (doesn't mark positions to market)


# ── Market Data (Mock – replace with yfinance / Alpaca / Polygon) ──────────────
def get_market_data(symbol: str, periods: int = 60) -> List[OHLCV]:
    """Generate synthetic OHLCV data. Replace with real API calls."""
    base_price = {"AAPL": 182.0, "TSLA": 250.0, "NVDA": 875.0, "GOOGL": 140.0}.get(symbol, 100.0)
    data = []
    price = base_price
    for i in range(periods):
        ts = (datetime.now(timezone.utc) - timedelta(days=periods - i)).strftime("%Y-%m-%d")
        change = random.gauss(0.001, 0.02)
        open_p = price
        close_p = price * (1 + change)
        high_p = max(open_p, close_p) * (1 + abs(random.gauss(0, 0.005)))
        low_p = min(open_p, close_p) * (1 - abs(random.gauss(0, 0.005)))
        volume = random.randint(20_000_000, 80_000_000)
        data.append(OHLCV(ts, round(open_p, 2), round(high_p, 2), round(low_p, 2), round(close_p, 2), volume))
        price = close_p
    return data


# ── Technical Analysis ────────────────────────────────────────────────────────
def calculate_sma(prices: List[float], period: int) -> float:
    if len(prices) < period:
        return prices[-1]
    return sum(prices[-period:]) / period


def calculate_rsi(prices: List[float], period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(-period, 0):
        delta = prices[i] - prices[i - 1]
        gains.append(max(delta, 0))
        losses.append(max(-delta, 0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_macd(prices: List[float]) -> tuple[float, float]:
    def ema(data, period):
        k = 2 / (period + 1)
        result = data[0]
        for p in data[1:]:
            result = p * k + result * (1 - k)
        return result
    if len(prices) < 26:
        return 0.0, 0.0
    ema12 = ema(prices[-12:], 12)
    ema26 = ema(prices[-26:], 26)
    macd = ema12 - ema26
    signal = ema([macd], 9)
    return round(macd, 4), round(signal, 4)


def compute_indicators(data: List[OHLCV]) -> TechnicalIndicators:
    closes = [d.close for d in data]
    volumes = [d.volume for d in data]
    sma20 = calculate_sma(closes, 20)
    sma50 = calculate_sma(closes, 50)
    rsi = calculate_rsi(closes)
    macd_val, macd_sig = calculate_macd(closes)
    std = (sum((c - sma20) ** 2 for c in closes[-20:]) / 20) ** 0.5
    return TechnicalIndicators(
        sma_20=round(sma20, 2),
        sma_50=round(sma50, 2),
        rsi=round(rsi, 2),
        macd=macd_val,
        macd_signal=macd_sig,
        bollinger_upper=round(sma20 + 2 * std, 2),
        bollinger_lower=round(sma20 - 2 * std, 2),
        volume_avg=round(sum(volumes[-20:]) / 20),
    )


# ── LLM Helper ───────────────────────────────────────────────────────────────
def get_client(provider: str):
    if provider == "openai":
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "gpt-4o"
    return Groq(api_key=os.environ["GROQ_API_KEY"]), "llama-3.3-70b-versatile"


# ── Trading Agent ─────────────────────────────────────────────────────────────
class TradingAgent:
    def __init__(self, provider: str = "openai", risk_tolerance: str = "medium"):
        self.client, self.model = get_client(provider)
        self.risk_tolerance = risk_tolerance
        self.portfolio = Portfolio()

    def analyze_signal(self, symbol: str, current_price: float, indicators: TechnicalIndicators, news: str = "") -> TradeSignal:
        """Use LLM to generate a trading signal based on technical indicators."""
        analysis_prompt = f"""
Analyze this stock and provide a trading signal.

Symbol: {symbol}
Current Price: ${current_price}
Risk Tolerance: {self.risk_tolerance}

Technical Indicators:
- SMA 20: ${indicators.sma_20} | SMA 50: ${indicators.sma_50}
- RSI: {indicators.rsi} (>70=overbought, <30=oversold)
- MACD: {indicators.macd} | Signal: {indicators.macd_signal}
- Bollinger Upper: ${indicators.bollinger_upper} | Lower: ${indicators.bollinger_lower}
- Avg Volume (20d): {indicators.volume_avg:,.0f}

{f'Recent News: {news}' if news else ''}

Provide your analysis as JSON:
{{
  "action": "BUY|SELL|HOLD",
  "confidence": 0.0-1.0,
  "reasoning": "detailed explanation",
  "risk_level": "LOW|MEDIUM|HIGH",
  "suggested_size": 0.0-0.2
}}
"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are an expert quantitative trader and technical analyst. Always respond with valid JSON only."},
                {"role": "user", "content": analysis_prompt},
            ],
            response_format={"type": "json_object"} if "gpt" in self.model else None,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(raw)
        return TradeSignal(**data)

    def execute_trade(self, symbol: str, signal: TradeSignal, current_price: float) -> Optional[Trade]:
        """Execute trade based on signal (paper trading)."""
        if signal.action == "HOLD" or signal.confidence < 0.6:
            print(f"  ⏸️  HOLD {symbol} (confidence={signal.confidence:.2f})")
            return None

        position_value = self.portfolio.total_value * signal.suggested_size
        quantity = position_value / current_price

        if signal.action == "BUY":
            if self.portfolio.cash >= position_value:
                self.portfolio.cash -= position_value
                self.portfolio.positions[symbol] = {
                    "qty": self.portfolio.positions.get(symbol, {}).get("qty", 0) + quantity,
                    "avg_price": current_price,
                }
                trade = Trade(
                    symbol=symbol, action="BUY", price=current_price,
                    quantity=quantity,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    reasoning=signal.reasoning,
                )
                self.portfolio.trades.append(trade)
                print(f"  ✅ BUY  {quantity:.2f} {symbol} @ ${current_price} | Total: ${position_value:.2f}")
                return trade
            else:
                print(f"  ❌ Insufficient cash for BUY {symbol}")

        elif signal.action == "SELL":
            pos = self.portfolio.positions.get(symbol)
            if pos and pos["qty"] > 0:
                sell_qty = min(quantity, pos["qty"])
                proceeds = sell_qty * current_price
                pnl = (current_price - pos["avg_price"]) * sell_qty
                self.portfolio.cash += proceeds
                pos["qty"] -= sell_qty
                trade = Trade(
                    symbol=symbol, action="SELL", price=current_price,
                    quantity=sell_qty,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    reasoning=signal.reasoning,
                    pnl=round(pnl, 2),
                )
                self.portfolio.trades.append(trade)
                print(f"  ✅ SELL {sell_qty:.2f} {symbol} @ ${current_price} | PnL: ${pnl:.2f}")
                return trade

        return None

    def run(self, symbols: List[str], rounds: int = 2) -> dict:
        print(f"\n{'='*60}")
        print(f"📈 Trading Agent  |  Risk: {self.risk_tolerance}  |  Cash: ${self.portfolio.cash:,.2f}")
        print(f"{'='*60}")

        for round_num in range(1, rounds + 1):
            print(f"\n--- Round {round_num} ---")
            for symbol in symbols:
                data = get_market_data(symbol, periods=60)
                current_price = data[-1].close
                indicators = compute_indicators(data)
                signal = self.analyze_signal(symbol, current_price, indicators)

                print(f"\n  {symbol} @ ${current_price}")
                print(f"  Signal: {signal.action} | Confidence: {signal.confidence:.0%} | Risk: {signal.risk_level}")
                print(f"  Reason: {signal.reasoning[:100]}...")

                self.execute_trade(symbol, signal, current_price)

        return self.get_summary()

    def get_summary(self) -> dict:
        total_pnl = sum(t.pnl for t in self.portfolio.trades)
        print(f"\n{'='*60}")
        print(f"📊 PORTFOLIO SUMMARY")
        print(f"Cash: ${self.portfolio.cash:,.2f}")
        print(f"Total Trades: {len(self.portfolio.trades)}")
        print(f"Total PnL: ${total_pnl:,.2f}")
        print(f"Positions: {dict(self.portfolio.positions)}")
        return {
            "cash": self.portfolio.cash,
            "trades": len(self.portfolio.trades),
            "total_pnl": total_pnl,
            "positions": self.portfolio.positions,
            "trade_log": [
                {"symbol": t.symbol, "action": t.action, "price": t.price, "pnl": t.pnl}
                for t in self.portfolio.trades
            ],
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"])
    parser.add_argument("--risk", default="medium", choices=["low", "medium", "high"])
    args = parser.parse_args()

    agent = TradingAgent(provider=args.provider, risk_tolerance=args.risk)
    summary = agent.run(symbols=["AAPL", "NVDA", "TSLA"], rounds=2)
    print(f"\n✅ Trading session complete!")
