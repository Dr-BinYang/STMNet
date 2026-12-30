# STMNet datasets

Use the scripts in this directory to download the 14 datasets used in the STMNet benchmark. Run the commands from the repository root. All paths in the table are relative to `dataset/`.

## Download all 14 datasets

```bash
bash dataset/download_all.sh
```

The scripts create the required directories, check existing files, and skip valid downloads. If a download fails, the batch stops at that dataset. Resolve the issue and rerun the same command. If Hugging Face returns HTTP 429, wait before retrying.

Use Bash on Linux, macOS, or Windows (Git Bash or WSL). Install a recent version of curl or wget, awk, gzip, and either sha256sum or shasum. Use LF line endings for shell scripts.

## Download one dataset

For example, to download PEMS03 or Wind independently, run the corresponding command.

```bash
bash dataset/download_PEMS03.sh
bash dataset/download_Wind.sh
```

| Dataset | Script | Variables | Interval | Local file |
|:---|:---|---:|:---|:---|
| ETTh2 | [download_ETTh2.sh](./download_ETTh2.sh) | 7 | 1 hour | `ETT-small/ETTh2.csv` |
| ETTm1 | [download_ETTm1.sh](./download_ETTm1.sh) | 7 | 15 min | `ETT-small/ETTm1.csv` |
| ETTm2 | [download_ETTm2.sh](./download_ETTm2.sh) | 7 | 15 min | `ETT-small/ETTm2.csv` |
| Weather | [download_Weather.sh](./download_Weather.sh) | 21 | 10 min | `weather/weather.csv` |
| Solar-Energy | [download_Solar-Energy.sh](./download_Solar-Energy.sh) | 137 | 10 min | `solar/solar_AL.txt` |
| Traffic | [download_Traffic.sh](./download_Traffic.sh) | 862 | 1 hour | `traffic/traffic.csv` |
| PEMS03 | [download_PEMS03.sh](./download_PEMS03.sh) | 358 | 5 min | `PEMS/PEMS03.npz` |
| PEMS04 | [download_PEMS04.sh](./download_PEMS04.sh) | 307 | 5 min | `PEMS/PEMS04.npz` |
| EWELD | [download_EWELD.sh](./download_EWELD.sh) | 10 | 15 min | `TIME-ProcessedCSV/EWELD_Load/15T/item0.csv` |
| NEM | [download_NEM.sh](./download_NEM.sh) | 10 | 5 min | `TIME-ProcessedCSV/OpenElectricity_NEM/5T/item0.csv` |
| Carpark | [download_Carpark.sh](./download_Carpark.sh) | 354 | 15 min | `TIME-ProcessedCSV/SG_Carpark/15T/item0.csv` |
| Wind | [download_Wind.sh](./download_Wind.sh) | 4 | 1 hour | `TIME-ProcessedCSV/NE_China_Wind/H/item0.csv` |
| Current | [download_Current.sh](./download_Current.sh) | 6 | 5 min | `TIME-ProcessedCSV/current_velocity/5T/NSW_SYD100_Sentinel-or-Monitor-Workhorse-ADCP-102.5_220718To221017.csv` |
| WaterQuality | [download_WaterQuality.sh](./download_WaterQuality.sh) | 6 | 15 min | `TIME-ProcessedCSV/Water_Quality_Darwin/15T/item_3.csv` |

## Sources and file selection

- **ETTh2, ETTm1, ETTm2, Weather, Traffic** use the [Time-Series-Library mirror](https://huggingface.co/datasets/thuml/Time-Series-Library).
- **Solar-Energy** uses the [Alabama photovoltaic series](https://github.com/laiguokun/multivariate-time-series-data/tree/master/solar-energy). The script extracts the compressed archive to a headerless text file.
- **PEMS03 and PEMS04** use the [PEMS NPZ mirror](https://huggingface.co/datasets/dunzane/time-series-dataset/tree/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS). For traffic flow, load the `data` array and select `data[:, :, 0]`. The 358 and 307 variables correspond to sensors. The scripts preserve the original NPZ files.
- **EWELD, NEM, Carpark, Wind, Current, WaterQuality** use selected files from [TIME-ProcessedCSV](https://huggingface.co/datasets/Real-TSF/TIME-ProcessedCSV/tree/683bb21b470f5a26586e1ab2295f0a2a1529ef0f). Each script downloads only the frequency and recording listed above. The `timestamp` column is excluded from the variable count.

The PEMS and TIME scripts pin repository revisions and verify SHA-256 checksums before replacing any local file. The listed files are downloaded from their respective hosts. Please consult the original providers for terms of use and citation information.
