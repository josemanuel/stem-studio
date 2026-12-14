# Stem Studio

Aplicación de escritorio (Python + Tkinter) para **separar pistas con Gabox Mel-Band Roformer FV4** y preparar los stems antes de editarlos en tu DAW (Reaper, etc.).

- **Separar** con modelos Mel-Band Roformer de Gabox (Vocals FV4 / Inst FV4). **Overlap por defecto: 8** (ajustable de 2 a 50).
- **Mezclador multipista**: formas de onda, mute / solo / volumen, reproducción sincronizada y comparación A/B entre pistas.
- **Efectos VST3** por pista (cadena con orden, editor propio del plugin) mediante [pedalboard](https://github.com/spotify/pedalboard), aplicados de forma *offline*.
- **Exportación** de stems (con o sin FX) y de la mezcla, en WAV 32-bit float o 24-bit.

> Los pesos de los modelos **no están en este repositorio**: `audio-separator` los descarga la primera vez que se usan. Consulta la licencia de cada modelo antes de redistribuir resultados.

## Requisitos

| Requisito | Notas |
|---|---|
| Python **3.10 – 3.12** | Recomendado 3.12. **Python 3.14 no funciona todavía** (algunas dependencias no tienen versión para él). |
| ffmpeg en el `PATH` | Windows: `winget install Gyan.FFmpeg` (y abrir una terminal nueva). |
| Tkinter | Incluido con el instalador oficial de Python para Windows/macOS. En Linux: `sudo apt install python3-tk`. |
| GPU NVIDIA (opcional) | Muy recomendable: los Roformer son lentos en CPU. |

## Instalación

### Windows (rápido)

Doble clic en `run_windows.bat`: crea el entorno virtual con Python 3.12, instala las dependencias y lanza la app. Si tienes GPU NVIDIA, edita el `.bat` y cambia `requirements.txt` por `requirements-gpu.txt`.

### Manual (cualquier sistema)

```bash
git clone https://github.com/<tu-usuario>/stem-studio.git
cd stem-studio
py -3.12 -m venv venv            # Windows;  en Linux/macOS: python3.12 -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt  # o requirements-gpu.txt (NVIDIA)
python stem_studio.py
```

## Uso

1. **Separar**: añade archivos, elige modelo (overlap 8 por defecto) y pulsa *Separar*. La primera vez se descarga el modelo.
2. **Mezclador**: los stems se cargan solos. Clic o arrastre sobre una onda para moverte; barra espaciadora = play/pausa. *Añadir pista…* permite cargar el original u otras separaciones para comparar.
3. **VST3**: botón *VST3…* en una pista → elige plugins (se buscan en las rutas estándar), ordénalos, abre su editor, ajusta y pulsa *Aplicar a la pista*. La casilla **FX** alterna original / procesado.
4. **Exportar**: *Exportar stems…* guarda cada pista (con FX si está activado) sin aplicar volumen/mute/solo, listos para tu DAW. *Exportar mezcla…* sí aplica faders, mute y solo.

## Limitaciones

- Los VST3 se aplican **offline**: no suenan en tiempo real mientras ajustas parámetros.
- Solo plugins de efecto VST3 (no instrumentos).
- Las colas de reverb/delay se cortan al final de la pista.
- El editor de un plugin bloquea la ventana de la cadena mientras está abierto.

## Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `Failed to build 'diffq-fixed'` al instalar | Estás usando Python 3.14. Usa Python 3.12 en un entorno virtual. |
| `No module named 'audioread'` | `pip install audioread onnxruntime` (ya incluidos en `requirements.txt`). |
| `[WinError 2] El sistema no puede encontrar el archivo especificado` | ffmpeg no está en el `PATH`. Instálalo y abre una terminal nueva. |
| Error al reproducir | `pip install sounddevice` y revisa el dispositivo de salida de Windows. |
| «Model not found» | `pip install -U audio-separator` (el registro de modelos se actualiza con el paquete). |

## Licencia y créditos

Distribuido bajo **GPL-3.0-or-later** (ver [`LICENSE`](LICENSE)); `pedalboard` es GPL-3.0, y combinarlo exige esa licencia.

- Modelos Mel-Band Roformer: **Gabox** (a través del registro de [python-audio-separator](https://github.com/karaokenerds/python-audio-separator), MIT).
- Arquitectura Mel-Band Roformer: Wang et al., *Mel-Band RoFormer for Music Source Separation*.
- Efectos y VST3: [pedalboard](https://github.com/spotify/pedalboard) (Spotify, GPL-3.0).
- VST es una marca registrada de Steinberg Media Technologies GmbH.
