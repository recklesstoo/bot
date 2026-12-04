// =====================================================================================================
// RbiNySweepReclaim  -  "RBI" (reversal del balance inicial) en NY: barrido + recuperación  (NinjaTrader 8)
//
// ESTADO: ESCRITA PERO NO COMPILADA NI PROBADA (no hay NinjaTrader en el entorno donde se escribió).
//         Puede necesitar retoques de sintaxis al compilar. SOLO cuentas de simulación por defecto.
//         Es la variante PRIMARIA NY_RBI_SWEEP_RECLAIM del prompt de TraderOS. NO es una regla verificada de
//         AlphaClub: es un proxy nuestro (ver RESEARCH_LOG.md). No hay ventaja demostrada.
//
// REGLAS (idénticas a research/alpha_proxies.py::run_rbi_ny)
//  - Gráfico de 5 minutos. Horas en Nueva York (ET). Barra etiquetada por su hora de INICIO.
//  - Balance = máx/mín de las 3 barras 09:30-09:45 ET. Se congela al cerrar la barra que empieza 09:40.
//  - Ventana de señal: barras que CIERRAN de 09:50 a 10:15 ET (inicio 09:45 a 10:10).
//  - Barrido + recuperación (sobre barra completa, nunca intrabarra):
//        LARGO : mínimo de la barra <= mín del balance - 1 tick  Y  cierre > mín del balance.
//        CORTO : máximo de la barra >= máx del balance + 1 tick Y  cierre < máx del balance.
//        Si una barra barre los dos lados no es señal y se sigue mirando la siguiente.
//  - Una sola señal por día (la primera); se opere o no (tamaño 0, lado desactivado). Sin reentrada.
//  - Entrada: a mercado en la apertura de la barra siguiente.
//  - Stop: 1 tick más allá del extremo barrido (mín de la barra de señal - 1 tick / máx + 1 tick). Fijo.
//  - Objetivo: TargetR x R (por defecto 1R), R = |entrada real - stop|.
//  - Salida por tiempo opcional (TimeStopMinutes, 0 = apagada) y cierre forzado a las 15:55 ET.
//  - Tamaño: contratos = floor(RiskUsd / (R x valor del punto)), tope MaxContracts; si da 0 se omite el día.
//
// REQUISITOS: gráfico de 5 minutos de MNQ/NQ/MES/ES. Sirve la sesión RTH (no hace falta ETH).
//  ChartTimeZoneId: zona en la que NinjaTrader muestra las barras (vacío = zona del PC).
//    Panamá: "SA Pacific Standard Time".  Nueva York: "Eastern Standard Time".
//
// SEGURIDAD
//  - Solo corre en cuentas cuyo nombre empiece por Sim, Playback o Backtest, salvo AllowLiveAccounts = true.
//  - Límite de pérdida diaria (DailyLossLimitUsd) y máximo de operaciones diarias (MaxTradesPerDay).
//  - El stop y el objetivo se envían DESPUÉS de confirmar el fill de la entrada (hay un instante sin
//    protección). Si el fill ya está más allá del stop, se cierra de inmediato.
//  - Si NinjaTrader se cierra con una posición abierta, la protección depende del broker (NO verificado).
// =====================================================================================================
#region Using declarations
using System;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.Cbi;
using NinjaTrader.NinjaScript;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    public class RbiNySweepReclaim : Strategy
    {
        private TimeZoneInfo srcTz, etTz;
        private readonly TimeSpan balStart = new TimeSpan(9, 30, 0);
        private readonly TimeSpan balEnd = new TimeSpan(9, 45, 0);        // cierre de la 3a barra del balance
        private readonly TimeSpan signalEnd = new TimeSpan(10, 15, 0);    // cierre de la ultima barra de senal
        private readonly TimeSpan exitClose = new TimeSpan(15, 55, 0);
        private const int BalBars = 3;
        private const int BarMinutes = 5;
        private bool disabled;
        private bool accountChecked;

        // ---------- estado del día ----------
        private DateTime curDate = DateTime.MinValue;
        private double balHigh, balLow;
        private int balCount;
        private bool balReady;
        private bool signalUsed;
        private int tradesToday;
        private double dayPnl;

        // ---------- estado de la operación ----------
        private bool isLong;
        private int plannedQty, filledQty, exitQty;
        private double entryFillSum, exitFillSum, stopLevel, targetPrice, commissionSum;
        private bool exitsPlaced;
        private int tradeSeq;
        private DateTime entryEt = DateTime.MinValue;
        private string exitReason = "";
        private Order entryOrder, stopOrder, targetOrder;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "RBI NY: barrido y recuperacion del balance 09:30-09:45 (solo simulacion por defecto)";
                Name = "RbiNySweepReclaim";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                IsFillLimitOnTouch = false;
                MaximumBarsLookBack = MaximumBarsLookBack.TwoHundredFiftySix;
                OrderFillResolution = OrderFillResolution.Standard;
                Slippage = 0;
                StartBehavior = StartBehavior.WaitUntilFlat;
                TimeInForce = TimeInForce.Gtc;
                TraceOrders = false;
                RealtimeErrorHandling = RealtimeErrorHandling.StopCancelClose;
                StopTargetHandling = StopTargetHandling.PerEntryExecution;
                BarsRequiredToTrade = 20;
                IsUnmanaged = true;

                RiskUsd = 100;              // limite del prompt de mision (cuentas de $50k)
                MaxContracts = 10;
                TargetR = 1.0;
                TimeStopMinutes = 0;
                DailyLossLimitUsd = 300;
                MaxTradesPerDay = 1;
                TradeLong = true;
                TradeShort = true;
                ChartTimeZoneId = "";
                AllowLiveAccounts = false;
            }
            else if (State == State.DataLoaded)
            {
                Setup();
            }
        }

        private void Setup()
        {
            if (BarsPeriod.BarsPeriodType != BarsPeriodType.Minute || BarsPeriod.Value != BarMinutes)
            {
                Print("RbiNySweepReclaim: el grafico debe ser de 5 minutos. Estrategia desactivada.");
                disabled = true;
                return;
            }
            try
            {
                etTz = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time");
                srcTz = string.IsNullOrEmpty(ChartTimeZoneId) ? TimeZoneInfo.Local : TimeZoneInfo.FindSystemTimeZoneById(ChartTimeZoneId);
            }
            catch (Exception e)
            {
                Print("RbiNySweepReclaim: zona horaria invalida (" + e.Message + "). Estrategia desactivada.");
                disabled = true;
                return;
            }
            Print("RbiNySweepReclaim: balance " + balStart + "-" + balEnd + " ET, senales hasta el cierre " + signalEnd
                  + ", objetivo " + TargetR + "R, riesgo $" + RiskUsd + ", salida por tiempo " + TimeStopMinutes + " min");
        }

        private DateTime ToEt(DateTime t)
        {
            return TimeZoneInfo.ConvertTime(DateTime.SpecifyKind(t, DateTimeKind.Unspecified), srcTz, etTz);
        }

        private void ResetDay(DateTime etDate)
        {
            curDate = etDate;
            balHigh = double.MinValue; balLow = double.MaxValue; balCount = 0; balReady = false;
            signalUsed = false; tradesToday = 0; dayPnl = 0;
        }

        protected override void OnBarUpdate()
        {
            if (disabled || BarsInProgress != 0 || CurrentBar < BarsRequiredToTrade) return;

            if (!accountChecked)
            {
                accountChecked = true;
                string acc = Account != null ? Account.Name : "";
                bool sim = acc.StartsWith("Sim") || acc.StartsWith("Playback") || acc.StartsWith("Backtest");
                if (!sim && !AllowLiveAccounts)
                {
                    Print("RbiNySweepReclaim: la cuenta '" + acc + "' no es de simulacion y AllowLiveAccounts=false. Estrategia desactivada.");
                    disabled = true;
                    return;
                }
            }

            DateTime et = ToEt(Time[0]);          // hora de CIERRE de la barra, en ET
            TimeSpan tod = et.TimeOfDay;
            if (et.Date != curDate) ResetDay(et.Date);

            // ----- balance 09:30-09:45 (barras que cierran 09:35, 09:40, 09:45) -----
            if (tod > balStart && tod <= balEnd)
            {
                balHigh = Math.Max(balHigh, High[0]); balLow = Math.Min(balLow, Low[0]); balCount++;
            }
            if (tod == balEnd)
            {
                balReady = balCount == BalBars;
                Print(curDate.ToString("yyyy-MM-dd") + " balance " + (balReady ? balLow.ToString("0.00") + "-" + balHigh.ToString("0.00") : "INCOMPLETO"));
            }

            // ----- salidas por tiempo -----
            if (Position.MarketPosition != MarketPosition.Flat)
            {
                bool timeStop = TimeStopMinutes > 0 && entryEt != DateTime.MinValue && (et - entryEt).TotalMinutes >= TimeStopMinutes;
                if (tod >= exitClose || timeStop)
                {
                    FlattenNow(timeStop && tod < exitClose ? "RBI TimeStop" : "RBI TimeExit");
                    return;
                }
            }

            // ----- señal -----
            bool inWindow = balReady && tod > balEnd && tod <= signalEnd;
            if (!inWindow || signalUsed || entryOrder != null || Position.MarketPosition != MarketPosition.Flat) return;
            if (tradesToday >= MaxTradesPerDay || dayPnl <= -DailyLossLimitUsd) return;

            double tick = TickSize;
            bool sweepLow = Low[0] <= balLow - tick && Close[0] > balLow;
            bool sweepHigh = High[0] >= balHigh + tick && Close[0] < balHigh;
            if (sweepLow == sweepHigh) return;    // ninguna, o las dos a la vez: no es senal

            signalUsed = true;                    // una sola senal por dia, se opere o no
            isLong = sweepLow;
            if ((isLong && !TradeLong) || (!isLong && !TradeShort)) return;

            stopLevel = Instrument.MasterInstrument.RoundToTickSize(isLong ? Low[0] - tick : High[0] + tick);
            double rEst = Math.Abs(Close[0] - stopLevel);
            double pv = Instrument.MasterInstrument.PointValue;
            int qty = rEst > 0 ? (int)Math.Floor(RiskUsd / (rEst * pv)) : 0;
            qty = Math.Min(qty, MaxContracts);
            if (qty < 1)
            {
                Print(et + " RBI senal omitida: tamano 0 (R estimado " + rEst.ToString("0.00") + " pts).");
                return;
            }

            plannedQty = qty; filledQty = 0; exitQty = 0; entryFillSum = 0; exitFillSum = 0; commissionSum = 0;
            exitsPlaced = false; exitReason = ""; entryEt = DateTime.MinValue;
            entryOrder = SubmitOrderUnmanaged(0, isLong ? OrderAction.Buy : OrderAction.SellShort, OrderType.Market,
                                              qty, 0, 0, "", "RBI Entry");
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity, int filled,
                                              double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string nativeError)
        {
            if (order.Name == "RBI Entry")
            {
                if (orderState == OrderState.Rejected || orderState == OrderState.Cancelled)
                {
                    Print("RBI entrada " + orderState + " " + nativeError);
                    if (filledQty == 0) entryOrder = null;
                }
            }
            else if (order.Name == "RBI Stop") stopOrder = order;
            else if (order.Name == "RBI Target") targetOrder = order;

            if ((order.Name == "RBI Stop" || order.Name == "RBI Target") && orderState == OrderState.Rejected)
            {
                Print("RBI proteccion RECHAZADA (" + order.Name + "): " + nativeError + ". Cerrando posicion.");
                FlattenNow("RBI Emergency");
            }
        }

        protected override void OnExecutionUpdate(Execution execution, string executionId, double price, int quantity,
                                                  MarketPosition marketPosition, string orderId, DateTime time)
        {
            if (execution == null || execution.Order == null) return;
            if (execution.Order.OrderState != OrderState.Filled && execution.Order.OrderState != OrderState.PartFilled) return;
            string n = execution.Order.Name;
            commissionSum += execution.Commission;

            if (n == "RBI Entry")
            {
                filledQty += quantity; entryFillSum += price * quantity;
                if (entryEt == DateTime.MinValue) entryEt = ToEt(time);
                if (filledQty >= plannedQty && !exitsPlaced) PlaceExits();
            }
            else if (n == "RBI Stop" || n == "RBI Target" || n == "RBI TimeExit" || n == "RBI TimeStop"
                     || n == "RBI Emergency" || n == "RBI Invalid")
            {
                exitQty += quantity; exitFillSum += price * quantity;
                if (exitReason == "") exitReason = n.Replace("RBI ", "");
                if (exitQty >= filledQty) FinishTrade();
            }
        }

        private void PlaceExits()
        {
            exitsPlaced = true;
            double entry = entryFillSum / filledQty;
            double r = Math.Abs(entry - stopLevel);
            bool bad = r <= 0 || (isLong && entry <= stopLevel) || (!isLong && entry >= stopLevel);
            if (bad) { FlattenNow("RBI Invalid"); return; }

            double raw = isLong ? entry + TargetR * r : entry - TargetR * r;
            targetPrice = Instrument.MasterInstrument.RoundToTickSize(raw);
            string oco = "RBI_" + (++tradeSeq) + "_" + DateTime.Now.Ticks;
            OrderAction exitAction = isLong ? OrderAction.Sell : OrderAction.BuyToCover;
            stopOrder = SubmitOrderUnmanaged(0, exitAction, OrderType.StopMarket, filledQty, 0, stopLevel, oco, "RBI Stop");
            targetOrder = SubmitOrderUnmanaged(0, exitAction, OrderType.Limit, filledQty, targetPrice, 0, oco, "RBI Target");
        }

        private void FlattenNow(string name)
        {
            if (stopOrder != null && (stopOrder.OrderState == OrderState.Working || stopOrder.OrderState == OrderState.Accepted))
                CancelOrder(stopOrder);
            if (targetOrder != null && (targetOrder.OrderState == OrderState.Working || targetOrder.OrderState == OrderState.Accepted))
                CancelOrder(targetOrder);
            int q = Position.Quantity;
            if (Position.MarketPosition == MarketPosition.Flat || q <= 0) return;
            SubmitOrderUnmanaged(0, Position.MarketPosition == MarketPosition.Long ? OrderAction.Sell : OrderAction.BuyToCover,
                                 OrderType.Market, q, 0, 0, "", name);
        }

        private void FinishTrade()
        {
            double entry = entryFillSum / Math.Max(filledQty, 1);
            double exit = exitFillSum / Math.Max(exitQty, 1);
            double pnl = (isLong ? exit - entry : entry - exit) * Instrument.MasterInstrument.PointValue * filledQty - commissionSum;
            dayPnl += pnl; tradesToday++;
            Print("RBITRADE," + curDate.ToString("yyyy-MM-dd") + "," + (isLong ? "long" : "short") + "," + filledQty + ","
                  + entry.ToString("0.00") + "," + stopLevel.ToString("0.00") + "," + targetPrice.ToString("0.00") + ","
                  + exit.ToString("0.00") + "," + exitReason + "," + pnl.ToString("0.00"));
            entryOrder = null; stopOrder = null; targetOrder = null;
            plannedQty = filledQty = exitQty = 0; entryFillSum = exitFillSum = commissionSum = 0; exitsPlaced = false;
            entryEt = DateTime.MinValue;
        }

        #region Properties
        [NinjaScriptProperty]
        [Range(1, double.MaxValue)]
        [Display(Name = "Riesgo por operacion (USD)", GroupName = "1. Riesgo", Order = 1)]
        public double RiskUsd { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Maximo de contratos", GroupName = "1. Riesgo", Order = 2)]
        public int MaxContracts { get; set; }

        [NinjaScriptProperty]
        [Range(1, double.MaxValue)]
        [Display(Name = "Limite de perdida diaria (USD)", GroupName = "1. Riesgo", Order = 3)]
        public double DailyLossLimitUsd { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10)]
        [Display(Name = "Maximo de operaciones al dia", GroupName = "1. Riesgo", Order = 4)]
        public int MaxTradesPerDay { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 10)]
        [Display(Name = "Objetivo (multiplos de R)", GroupName = "2. Reglas", Order = 1)]
        public double TargetR { get; set; }

        [NinjaScriptProperty]
        [Range(0, 390)]
        [Display(Name = "Salida por tiempo, minutos (0 = apagada)", GroupName = "2. Reglas", Order = 2)]
        public int TimeStopMinutes { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Operar largos", GroupName = "2. Reglas", Order = 3)]
        public bool TradeLong { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Operar cortos", GroupName = "2. Reglas", Order = 4)]
        public bool TradeShort { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Zona horaria del grafico (vacio = PC)", GroupName = "3. Tiempo", Order = 1)]
        public string ChartTimeZoneId { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Permitir cuentas reales", GroupName = "4. Seguridad", Order = 1)]
        public bool AllowLiveAccounts { get; set; }
        #endregion
    }
}
