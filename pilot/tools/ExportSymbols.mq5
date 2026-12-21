//+------------------------------------------------------------------+
//| ExportSymbols.mq5                                                |
//| Exporta todos los símbolos del servidor (Darwinex Zero) a CSV    |
//| con datos de negociación y liquidez de los últimos 20 días.      |
//|                                                                  |
//| Uso: MT5 > Archivo > Abrir carpeta de datos > MQL5/Scripts,      |
//| copiar este archivo, compilar en MetaEditor (F7) y arrastrar el  |
//| script a cualquier gráfico. Mejor con el mercado de EE. UU.      |
//| abierto (15:30-22:00 hora de Madrid) para que el diferencial sea |
//| representativo. Resultado: MQL5/Files/darwinex_symbols.csv       |
//+------------------------------------------------------------------+
#property script_show_inputs
input int    InpDays   = 20;                      // días para volumen medio
input string InpFile   = "darwinex_symbols.csv";  // archivo de salida

string TradeModeStr(long m)
  {
   switch((int)m)
     {
      case SYMBOL_TRADE_MODE_DISABLED:  return "DISABLED";
      case SYMBOL_TRADE_MODE_LONGONLY:  return "LONGONLY";
      case SYMBOL_TRADE_MODE_SHORTONLY: return "SHORTONLY";
      case SYMBOL_TRADE_MODE_CLOSEONLY: return "CLOSEONLY";
      case SYMBOL_TRADE_MODE_FULL:      return "FULL";
     }
   return IntegerToString(m);
  }

void OnStart()
  {
   int h = FileOpen(InpFile, FILE_WRITE | FILE_CSV | FILE_ANSI, ';');
   if(h == INVALID_HANDLE) { Print("No se pudo abrir ", InpFile); return; }
   FileWrite(h, "symbol", "path", "description", "isin", "exchange", "sector", "industry",
             "currency_profit", "trade_mode", "calc_mode", "contract_size", "volume_min",
             "volume_step", "digits", "point", "bid", "ask", "spread_points",
             "swap_mode", "swap_long", "swap_short", "margin_initial", "margin_rate_long",
             "bars_d1", "avg_close", "avg_tick_volume", "avg_real_volume", "avg_dollar_volume");

   int n = SymbolsTotal(false);
   for(int i = 0; i < n; i++)
     {
      string s = SymbolName(i, false);
      bool was_selected = (bool)SymbolInfoInteger(s, SYMBOL_SELECT);
      if(!was_selected) SymbolSelect(s, true);

      MqlRates r[];
      int got = CopyRates(s, PERIOD_D1, 1, InpDays, r);   // excluye la barra de hoy
      if(got <= 0) { Sleep(50); got = CopyRates(s, PERIOD_D1, 1, InpDays, r); }
      double sc = 0, stv = 0, srv = 0, sdv = 0;
      for(int k = 0; k < got; k++)
        {
         sc  += r[k].close;
         stv += (double)r[k].tick_volume;
         srv += (double)r[k].real_volume;
         sdv += r[k].close * (double)r[k].real_volume;
        }
      double g = (got > 0 ? got : 1);
      double mrl = 0, mrm = 0;
      SymbolInfoMarginRate(s, ORDER_TYPE_BUY, mrl, mrm);

      FileWrite(h, s,
                SymbolInfoString(s, SYMBOL_PATH),
                SymbolInfoString(s, SYMBOL_DESCRIPTION),
                SymbolInfoString(s, SYMBOL_ISIN),
                SymbolInfoString(s, SYMBOL_EXCHANGE),
                SymbolInfoString(s, SYMBOL_SECTOR_NAME),
                SymbolInfoString(s, SYMBOL_INDUSTRY_NAME),
                SymbolInfoString(s, SYMBOL_CURRENCY_PROFIT),
                TradeModeStr(SymbolInfoInteger(s, SYMBOL_TRADE_MODE)),
                SymbolInfoInteger(s, SYMBOL_TRADE_CALC_MODE),
                SymbolInfoDouble(s, SYMBOL_TRADE_CONTRACT_SIZE),
                SymbolInfoDouble(s, SYMBOL_VOLUME_MIN),
                SymbolInfoDouble(s, SYMBOL_VOLUME_STEP),
                SymbolInfoInteger(s, SYMBOL_DIGITS),
                SymbolInfoDouble(s, SYMBOL_POINT),
                SymbolInfoDouble(s, SYMBOL_BID),
                SymbolInfoDouble(s, SYMBOL_ASK),
                SymbolInfoInteger(s, SYMBOL_SPREAD),
                SymbolInfoInteger(s, SYMBOL_SWAP_MODE),
                SymbolInfoDouble(s, SYMBOL_SWAP_LONG),
                SymbolInfoDouble(s, SYMBOL_SWAP_SHORT),
                SymbolInfoDouble(s, SYMBOL_MARGIN_INITIAL),
                mrl,
                got, sc / g, stv / g, srv / g, sdv / g);

      if(!was_selected) SymbolSelect(s, false);
     }
   FileClose(h);
   PrintFormat("Exportados %d símbolos a MQL5/Files/%s", n, InpFile);
  }
//+------------------------------------------------------------------+
