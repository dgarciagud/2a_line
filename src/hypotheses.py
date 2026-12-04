"""Hipótesis prerregistradas (escritas ANTES de mirar los resultados).

Para cada una de las 46 características de Chen, Pelger y Zhu (2024):
signo esperado de su relación con el retorno del mes siguiente (+1, -1, o 0
si la literatura no da una predicción clara -> contraste bilateral), tema de
Jensen, Kelly y Pedersen (2023) al que se asigna a priori, y referencia.
Definiciones según Freyberger, Neuhierl y Weber (2020) y CPZ (2024, apéndice).
"""
import pandas as pd

from common import TAB

H = [
    # char, descripción, signo, tema JKP, referencia
    ("A2ME", "Activos / capitalización", +1, "value", "Bhandari (1988)"),
    ("AC", "Devengos (accruals)", -1, "accruals", "Sloan (1996)"),
    ("AT", "Activos totales", -1, "size", "Gandhi y Lustig (2015)"),
    ("ATO", "Rotación de activos netos (ventas/NOA)", +1, "profitability", "Soliman (2008)"),
    ("BEME", "Valor contable / mercado", +1, "value", "Rosenberg et al. (1985); Fama y French (1992)"),
    ("Beta", "Beta CAPM (diaria)", -1, "low_risk", "Frazzini y Pedersen (2014)"),
    ("C", "Caja / activos", +1, "low_leverage", "Palazzo (2012)"),
    ("CF", "Flujo de caja / valor contable", +1, "profitability", "Hou, Karolyi y Kho (2011)"),
    ("CF2P", "Flujo de caja / precio", +1, "value", "Lakonishok, Shleifer y Vishny (1994)"),
    ("CTO", "Rotación de capital (ventas/activos)", +1, "quality", "Haugen y Baker (1996)"),
    ("D2A", "Amortización / activos", 0, "investment", "Freyberger et al. (2020), sin prior claro"),
    ("D2P", "Rentabilidad por dividendo", +1, "value", "Litzenberger y Ramaswamy (1982)"),
    ("DPI2A", "Var. inmovilizado e inventarios / activos", -1, "investment", "Lyandres et al. (2008)"),
    ("E2P", "Beneficio / precio", +1, "value", "Basu (1983)"),
    ("FC2Y", "Costes fijos / ventas", +1, "quality", "D'Acunto et al. (2018)"),
    ("IdioVol", "Volatilidad idiosincrática", -1, "low_risk", "Ang et al. (2006)"),
    ("Investment", "Crecimiento de activos", -1, "investment", "Cooper, Gulen y Schill (2008)"),
    ("Lev", "Apalancamiento", 0, "low_leverage", "Bhandari (1988) (+) vs. JKP bajo apalancamiento (-)"),
    ("LME", "Capitalización (tamaño) retardada", -1, "size", "Banz (1981)"),
    ("LT_Rev", "Reversión a largo plazo (t-60 a t-13)", -1, "value", "De Bondt y Thaler (1985)"),
    ("LTurnover", "Rotación de acciones (volumen/acciones)", -1, "low_risk", "Datar, Naik y Radcliffe (1998)"),
    ("MktBeta", "Beta de mercado (mensual, 60m)", -1, "low_risk", "Fama y MacBeth (1973); Frazzini y Pedersen (2014)"),
    ("NI", "Emisión neta de acciones", -1, "value", "Pontiff y Woodgate (2008)"),
    ("NOA", "Activos operativos netos", -1, "investment", "Hirshleifer et al. (2004)"),
    ("OA", "Devengos operativos", -1, "accruals", "Sloan (1996)"),
    ("OL", "Apalancamiento operativo", +1, "quality", "Novy-Marx (2011)"),
    ("OP", "Rentabilidad operativa", +1, "profitability", "Fama y French (2015)"),
    ("PCM", "Margen precio-coste", +1, "profitability", "Gorodnichenko y Weber (2016)"),
    ("PM", "Margen de beneficio", +1, "profitability", "Soliman (2008)"),
    ("PROF", "Rentabilidad bruta", +1, "profitability", "Novy-Marx (2013)"),
    ("Q", "Q de Tobin", -1, "value", "Freyberger et al. (2020)"),
    ("r2_1", "Retorno del mes t-1 (saltando el último)", 0, "momentum", "Heston y Sadka (2008), sin prior claro"),
    ("r12_2", "Momentum 12-2", +1, "momentum", "Jegadeesh y Titman (1993)"),
    ("r12_7", "Momentum intermedio 12-7", +1, "momentum", "Novy-Marx (2012)"),
    ("r36_13", "Retorno t-36 a t-13", -1, "value", "De Bondt y Thaler (1985)"),
    ("Rel2High", "Precio / máximo de 52 semanas", +1, "momentum", "George y Hwang (2004)"),
    ("Resid_Var", "Varianza residual", -1, "low_risk", "Ang et al. (2006)"),
    ("RNA", "Rentabilidad de activos operativos netos", +1, "profitability", "Soliman (2008)"),
    ("ROA", "Rentabilidad sobre activos", +1, "profitability", "Balakrishnan et al. (2010)"),
    ("ROE", "Rentabilidad sobre fondos propios", +1, "profitability", "Haugen y Baker (1996)"),
    ("S2P", "Ventas / precio", +1, "value", "Lewellen (2015)"),
    ("SGA2S", "Gastos generales y de venta / ventas", +1, "quality", "Eisfeldt y Papanikolaou (2013)"),
    ("Spread", "Horquilla bid-ask", +1, "size", "Amihud y Mendelson (1986)"),
    ("ST_REV", "Retorno del último mes (reversión)", -1, "short_term_reversal", "Jegadeesh (1990)"),
    ("SUV", "Volumen no explicado estandarizado", +1, "momentum", "Garfinkel (2009)"),
    ("Variance", "Varianza del retorno", -1, "low_risk", "Ang et al. (2006)"),
]

HYP = pd.DataFrame(H, columns=["char", "descripcion", "signo_esperado", "tema_jkp", "referencia"]).set_index("char")

if __name__ == "__main__":
    assert len(HYP) == 46
    HYP.to_csv(TAB / "f0_hipotesis_prerregistradas.csv")
    print(HYP.groupby("tema_jkp").size())
