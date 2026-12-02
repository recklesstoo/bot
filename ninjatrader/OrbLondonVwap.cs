// =====================================================================================================
// OrbLondonVwap  -  Opening Range Breakout con filtro "VWAP vs rango de Londres"  (NinjaTrader 8)
//
// ESTADO: ESCRITA PERO NO COMPILADA NI PROBADA (no hay NinjaTrader en el entorno donde se escribió).
//         Puede necesitar retoques de sintaxis al compilar. SOLO cuentas de simulación por defecto.
//
// REGLAS (mismas que la investigación; ver RESEARCH_LOG.md):
//  - Gráfico de 5 minutos. Horas en Nueva York (ET). Barra etiquetada por su hora de INICIO.
//  - Rango de apertura (OR) = máx/mín de las 3 primeras barras de la sesión (15 min):
//        Índices (MNQ/MES/NQ/ES): 09:30-09:45 ET        Oro (MGC/GC): 08:20-08:35 ET
//  - Señal: primera barra cuyo CIERRE queda estrictamente fuera del OR, desde la barra que empieza al
//        terminar el OR hasta la barra de inicio 11:25 (índices) / 10:55 (oro). Una operación al día.
//  - Entrada: a mercado en la apertura de la barra siguiente (orden enviada al cierre de la barra de señal).
//  - Stop: lado opuesto del OR (largo = mínimo del OR, corto = máximo del OR). Fijo; no se mueve.
//  - Objetivo: TargetR x R (por defecto 2R), R = |entrada - stop| medido con el precio real de entrada.
//  - Cierre forzado: apertura de la barra 15:55 ET (índices) / 13:25 ET (oro).
//  - Tamaño: contratos = floor(RiskUsd / (R x valor del punto)), tope MaxContracts. Si da 0, se omite el día.
//  - FILTRO (por día, se evalúa al terminar el OR):
//        VwapAlignedWithLondon: LARGO solo si VWAP > máximo de Londres; CORTO solo si VWAP < mínimo de Londres.
//        VwapOutsideLondon    : opera cualquiera de los dos lados solo si el VWAP está FUERA del rango de Londres.
//        None                 : sin filtro.
//    Londres = barras 03:00-07:00 ET.  VWAP = precio típico (H+L+C)/3 ponderado por volumen, anclado a las 08:00 ET.
//
// REQUISITOS DEL GRÁFICO / STRATEGY ANALYZER
//  - Serie de 5 minutos con sesión de 24 horas (plantilla ETH, p. ej. "CME US Index Futures ETH"), para que
//    existan las barras de 03:00 a 07:00 ET. Sin ellas el filtro bloquea el día (por seguridad).
//  - ChartTimeZoneId: la zona horaria en la que NinjaTrader muestra las barras (vacío = zona del PC).
//    Panamá: "SA Pacific Standard Time".  Nueva York: "Eastern Standard Time".
//  - Costos del análisis: 1 tick de deslizamiento por lado y $0.50 por contrato y lado, para comparar.
//
// SEGURIDAD
//  - Solo corre en cuentas cuyo nombre empiece por Sim, Playback o Backtest, salvo AllowLiveAccounts = true.
//  - Límite de pérdida diaria (DailyLossLimitUsd) y máximo de operaciones diarias (MaxTradesPerDay).
//  - El stop y el objetivo se envían DESPUÉS de confirmar el fill de la entrada (hay un instante sin
//    protección). Si el fill ya está más allá del stop, se cierra de inmediato.
//  - Si NinjaTrader se cierra con una posición abierta, la protección depende de que el broker conserve
//    las órdenes (NO verificado). No la uses con dinero real sin comprobarlo.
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
    public enum OrbFilterMode { None, VwapAlignedWithLondon, VwapOutsideLondon }
    public enum OrbMarketProfile { Auto, EquityIndex, Gold }

    public class OrbLondonVwap : Strategy
    {
        // ---------- configuración de la sesión (en ET) ----------
        private TimeZoneInfo srcTz, etTz;
        private TimeSpan orStart, orEnd, lastSignalLabel, exitLabel;
        private readonly TimeSpan londonStart = new TimeSpan(3, 0, 0);
        private readonly TimeSpan londonEnd = new TimeSpan(7, 0, 0);
        private readonly TimeSpan vwapAnchor = new TimeSpan(8, 0, 0);
        private const int OrBars = 3;
        private const int BarMinutes = 5;
        private bool disabled;
        private bool accountChecked;

        // ---------- estado del día ----------
        private DateTime curDate = DateTime.MinValue;
        private double orHigh, orLow;
        private int orBarCount;
        private bool orReady;
        private double lonHigh, lonLow;
        private bool hasLondon;
        private double pvSum, vSum;
        private bool filterLong, filterShort, filterEvaluated;
        private bool signalUsed;
        private int tradesToday;
        private double dayPnl;

        // ---------- estado de la operación ----------
        private bool isLong;
        private int plannedQty, filledQty, exitQty;
        private double entryFillSum, exitFillSum, stopLevel, targetPrice, commissionSum;
        private bool exitsPlaced;
        private int tradeSeq;
        private string exitReason = "";
        private Order entryOrder, stopOrder, targetOrder;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "ORB con filtro VWAP vs Londres (solo simulación por defecto)";
                Name = "OrbLondonVwap";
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

                RiskUsd = 400;              // 400 reproduce la investigación; con 100 casi no entran operaciones (stop ~80 pts)
                MaxContracts = 10;
                TargetR = 2.0;
                DailyLossLimitUsd = 300;
                MaxTradesPerDay = 1;
                TradeLong = true;
                TradeShort = true;
                Filter = OrbFilterMode.VwapAlignedWithLondon;
                Profile = OrbMarketProfile.Auto;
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
                Print("OrbLondonVwap: el gráfico debe ser de 5 minutos. Estrategia desactivada.");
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
                Print("OrbLondonVwap: zona horaria inválida (" + e.Message + "). Estrategia desactivada.");
                disabled = true;
                return;
            }

            string root = Instrument.MasterInstrument.Name.ToUpperInvariant();
            bool gold = Profile == OrbMarketProfile.Gold
                        || (Profile == OrbMarketProfile.Auto && (root.StartsWith("MGC") || root.StartsWith("GC")));
            if (gold)
            {
                orStart = new TimeSpan(8, 20, 0);
                lastSignalLabel = new TimeSpan(10, 55, 0);
                exitLabel = new TimeSpan(13, 25, 0);
            }
            else
            {
                orStart = new TimeSpan(9, 30, 0);
                lastSignalLabel = new TimeSpan(11, 25, 0);
                exitLabel = new TimeSpan(15, 55, 0);
            }
            orEnd = orStart + TimeSpan.FromMinutes(OrBars * BarMinutes);
            Print("OrbLondonVwap " + (gold ? "[ORO]" : "[INDICE]") + " OR " + orStart + "-" + orEnd + " ET, ultima barra de senal " + lastSignalLabel
                  + ", salida forzada " + exitLabel + ", filtro " + Filter + ", riesgo $" + RiskUsd);
        }

        private DateTime ToEt(DateTime t)
        {
            return TimeZoneInfo.ConvertTime(DateTime.SpecifyKind(t, DateTimeKind.Unspecified), srcTz, etTz);
        }

        private void ResetDay(DateTime etDate)
        {
            curDate = etDate;
            orHigh = double.MinValue; orLow = double.MaxValue; orBarCount = 0; orReady = false;
            lonHigh = double.MinValue; lonLow = double.MaxValue; hasLondon = false;
            pvSum = 0; vSum = 0;
            filterLong = filterShort = filterEvaluated = false;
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
                    Print("OrbLondonVwap: la cuenta '" + acc + "' no es de simulación y AllowLiveAccounts=false. Estrategia desactivada.");
                    disabled = true;
                    return;
                }
            }

            DateTime et = ToEt(Time[0]);          // hora de CIERRE de la barra, en ET
            TimeSpan tod = et.TimeOfDay;
            if (et.Date != curDate) ResetDay(et.Date);

            // ----- acumulación del contexto del día -----
            if (tod > londonStart && tod <= londonEnd)
            {
                lonHigh = Math.Max(lonHigh, High[0]); lonLow = Math.Min(lonLow, Low[0]); hasLondon = true;
            }
            if (tod > vwapAnchor && tod <= orEnd)
            {
                double typical = (High[0] + Low[0] + Close[0]) / 3.0;
                pvSum += typical * Volume[0]; vSum += Volume[0];
            }
            if (tod > orStart && tod <= orEnd)
            {
                orHigh = Math.Max(orHigh, High[0]); orLow = Math.Min(orLow, Low[0]); orBarCount++;
            }
            if (tod == orEnd) FinalizeOr();

            // ----- cierre forzado -----
            if (Position.MarketPosition != MarketPosition.Flat && tod >= exitLabel)
            {
                FlattenNow("ORB TimeExit");
                return;
            }

            // ----- señal -----
            bool inWindow = orReady && tod >= orEnd + TimeSpan.FromMinutes(BarMinutes)
                            && tod <= lastSignalLabel + TimeSpan.FromMinutes(BarMinutes);
            if (!inWindow || signalUsed || entryOrder != null || Position.MarketPosition != MarketPosition.Flat) return;
            if (tradesToday >= MaxTradesPerDay || dayPnl <= -DailyLossLimitUsd) return;

            bool goLong = TradeLong && filterLong && Close[0] > orHigh;
            bool goShort = TradeShort && filterShort && Close[0] < orLow;
            if (!goLong && !goShort) return;
            signalUsed = true;                    // una sola señal por día, se opere o no

            isLong = goLong;
            stopLevel = Instrument.MasterInstrument.RoundToTickSize(isLong ? orLow : orHigh);
            double rEst = Math.Abs(Close[0] - stopLevel);
            double pv = Instrument.MasterInstrument.PointValue;
            int qty = rEst > 0 ? (int)Math.Floor(RiskUsd / (rEst * pv)) : 0;
            qty = Math.Min(qty, MaxContracts);
            if (qty < 1)
            {
                Print(et + " ORB senal omitida: tamano 0 (R estimado " + rEst.ToString("0.00") + " pts).");
                return;
            }

            plannedQty = qty; filledQty = 0; exitQty = 0; entryFillSum = 0; exitFillSum = 0; commissionSum = 0;
            exitsPlaced = false; exitReason = "";
            entryOrder = SubmitOrderUnmanaged(0, isLong ? OrderAction.Buy : OrderAction.SellShort, OrderType.Market,
                                              qty, 0, 0, "", "ORB Entry");
        }

        private void FinalizeOr()
        {
            orReady = orBarCount == OrBars;
            double vwap = vSum > 0 ? pvSum / vSum : double.NaN;
            bool ctx = hasLondon && vSum > 0;
            switch (Filter)
            {
                case OrbFilterMode.None:
                    filterLong = filterShort = true; break;
                case OrbFilterMode.VwapAlignedWithLondon:
                    filterLong = ctx && vwap > lonHigh;
                    filterShort = ctx && vwap < lonLow; break;
                case OrbFilterMode.VwapOutsideLondon:
                    bool outside = ctx && (vwap > lonHigh || vwap < lonLow);
                    filterLong = filterShort = outside; break;
            }
            filterEvaluated = true;
            Print(curDate.ToString("yyyy-MM-dd") + " OR " + (orReady ? orLow.ToString("0.00") + "-" + orHigh.ToString("0.00") : "INCOMPLETO")
                  + " | VWAP " + vwap.ToString("0.00") + " | Londres " + (hasLondon ? lonLow.ToString("0.00") + "-" + lonHigh.ToString("0.00") : "SIN DATOS")
                  + " | largo " + filterLong + " corto " + filterShort);
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity, int filled,
                                              double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string nativeError)
        {
            if (order.Name == "ORB Entry")
            {
                if (orderState == OrderState.Rejected || orderState == OrderState.Cancelled)
                {
                    Print("ORB entrada " + orderState + " " + nativeError);
                    if (filledQty == 0) entryOrder = null;
                }
            }
            else if (order.Name == "ORB Stop") stopOrder = order;
            else if (order.Name == "ORB Target") targetOrder = order;

            if ((order.Name == "ORB Stop" || order.Name == "ORB Target") && orderState == OrderState.Rejected)
            {
                Print("ORB protección RECHAZADA (" + order.Name + "): " + nativeError + ". Cerrando posición.");
                FlattenNow("ORB Emergency");
            }
        }

        protected override void OnExecutionUpdate(Execution execution, string executionId, double price, int quantity,
                                                  MarketPosition marketPosition, string orderId, DateTime time)
        {
            if (execution == null || execution.Order == null) return;
            if (execution.Order.OrderState != OrderState.Filled && execution.Order.OrderState != OrderState.PartFilled) return;
            string n = execution.Order.Name;
            commissionSum += execution.Commission;

            if (n == "ORB Entry")
            {
                filledQty += quantity; entryFillSum += price * quantity;
                if (filledQty >= plannedQty && !exitsPlaced) PlaceExits();
            }
            else if (n == "ORB Stop" || n == "ORB Target" || n == "ORB TimeExit" || n == "ORB Emergency" || n == "ORB Invalid")
            {
                exitQty += quantity; exitFillSum += price * quantity;
                if (exitReason == "") exitReason = n.Replace("ORB ", "");
                if (exitQty >= filledQty) FinishTrade();
            }
        }

        private void PlaceExits()
        {
            exitsPlaced = true;
            double entry = entryFillSum / filledQty;
            double r = Math.Abs(entry - stopLevel);
            bool bad = r <= 0 || (isLong && entry <= stopLevel) || (!isLong && entry >= stopLevel);
            if (bad) { FlattenNow("ORB Invalid"); return; }

            double raw = isLong ? entry + TargetR * r : entry - TargetR * r;
            targetPrice = Instrument.MasterInstrument.RoundToTickSize(raw);
            string oco = "ORB_" + (++tradeSeq) + "_" + DateTime.Now.Ticks;
            OrderAction exitAction = isLong ? OrderAction.Sell : OrderAction.BuyToCover;
            stopOrder = SubmitOrderUnmanaged(0, exitAction, OrderType.StopMarket, filledQty, 0, stopLevel, oco, "ORB Stop");
            targetOrder = SubmitOrderUnmanaged(0, exitAction, OrderType.Limit, filledQty, targetPrice, 0, oco, "ORB Target");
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
            Print("ORBTRADE," + curDate.ToString("yyyy-MM-dd") + "," + (isLong ? "long" : "short") + "," + filledQty + ","
                  + entry.ToString("0.00") + "," + stopLevel.ToString("0.00") + "," + targetPrice.ToString("0.00") + ","
                  + exit.ToString("0.00") + "," + exitReason + "," + pnl.ToString("0.00"));
            entryOrder = null; stopOrder = null; targetOrder = null;
            plannedQty = filledQty = exitQty = 0; entryFillSum = exitFillSum = commissionSum = 0; exitsPlaced = false;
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
        [Range(0.5, 10)]
        [Display(Name = "Objetivo (multiplos de R)", GroupName = "2. Reglas", Order = 1)]
        public double TargetR { get; set; }

        [NinjaScriptProperty]
        [Range(1, double.MaxValue)]
        [Display(Name = "Limite de perdida diaria (USD)", GroupName = "1. Riesgo", Order = 3)]
        public double DailyLossLimitUsd { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10)]
        [Display(Name = "Maximo de operaciones al dia", GroupName = "1. Riesgo", Order = 4)]
        public int MaxTradesPerDay { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Operar largos", GroupName = "2. Reglas", Order = 2)]
        public bool TradeLong { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Operar cortos", GroupName = "2. Reglas", Order = 3)]
        public bool TradeShort { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Filtro de entrada", GroupName = "2. Reglas", Order = 4)]
        public OrbFilterMode Filter { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Perfil de mercado", GroupName = "2. Reglas", Order = 5)]
        public OrbMarketProfile Profile { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Zona horaria del grafico (vacio = PC)", GroupName = "3. Tiempo", Order = 1)]
        public string ChartTimeZoneId { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Permitir cuentas reales", GroupName = "4. Seguridad", Order = 1)]
        public bool AllowLiveAccounts { get; set; }
        #endregion
    }
}
