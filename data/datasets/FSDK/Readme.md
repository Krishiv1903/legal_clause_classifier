# FB-SDK-Settings Dataset (v1.0)  
### Privacy-relevant configuration of Facebook Android SDKs in 6,000+ mobile apps

---

## Usage Information
© 2025 — released under **Creative Commons Attribution 4.0 International (CC-BY-4.0)**.

This dataset accompanies the article

> **Privacy Settings of Third-Party Libraries in Android Apps: A Study of Facebook SDKs**  
> *Proceedings on Privacy Enhancing Technologies* **2025 (2)**, pp. 173–187.  
> **David Rodríguez** (Universidad Politécnica de Madrid), **Joseph A. Calandrino**, **José M. del Álamo** (Universidad Politécnica de Madrid), **Norman Sadeh** (Carnegie Mellon University).  
> DOI: https://doi.org/10.56553/popets-2025-0056

For questions or commercial licensing please contact **david.rtorrado@upm.es**.  
By downloading or using the data you agree to the terms in `LICENSE` (CC-BY-4.0).

### How to cite  
Please cite the paper above when using this dataset.

A courtesy copy of any publication or report that uses the data is welcome at the address above.

---

## Overview
The dataset captures the state of **six privacy-related settings** exposed by the Facebook Android SDK and Audience Network SDK across:

- **6,244** popular Android apps, selected from the AndroZoo dataset.

**Collection period:** 2024-04-25 – 2024-05-20  
**Device & OS:** Redmi10, Android 11 (API 30)

Typical research questions:

- What fraction of apps disable `AutoLogAppEvents`?
- Do developers modify privacy settings during runtime?
- What are the default privacy settings in popular Android apps?

---

## File Structure
```
fb-sdk-settings/
 ├─ Frida_FB_analysis.csv          # 
 ├─ README.md                      # this document
 └─ LICENSE                        # CC-BY-4.0
```

---

## Column Description (`Frida_FB_analysis.csv`)

| Column name                              | Type             | Description                                                                                                                      |
|------------------------------------------|------------------|----------------------------------------------------------------------------------------------------------------------------------|
| `asctime`                                | timestamp        | Date & time of measurement (`YYYY-MM-DD HH:MM:SS,mmm`).                                                                          |
| `apk`                                    | string           | Android package name (e.g. `com.example.app`).                                                                                   |
| `version`                                | integer          | `versionCode` extracted from the APK.                                                                                            |
| `phase`                                  | enum             | `idle` = no interaction with the app, `dynamic` = interaction with the app via Exerciser Monkey.                                 |
| `TPL`                                    | string           | Third-party library analysed (always **Facebook SDK** here).                                                                     |
| `Type`                                   | enum             | SDK module — `Core` or `Audience Network`.                                                                                       |
| `Integrated`                             | boolean or empty | Library present in APK (`True`) or not (`False`). Blank when checking other aspects of the SDK (e.g., settings' values).         |
| `Initialized`                            | boolean or empty | Library initialised at runtime (`True`) or not (`False`). Blank when checking other aspects of the SDK (e.g., settings' values). |
| `SDK_Version`                            | nullable string  | Version string of the SDK detected (e.g. `16.3.0`).                                                                              |
| `Method`                                 | nullable string  | Getter invoked to read a setting (e.g. `getAutoLogAppEventsEnabled`).                                                            |
| `Enabled`                                | nullable boolean | Current value of the setting (match with Method column).                                                                         |
| `Value`                                  | nullable boolean | Same value captured via static inspection; kept for mirror checks.                                                               |
| `OldValue`                               | nullable boolean | Previous value of the setting (only for the setter methods).                                                                     |
| `NewValue`                               | nullable boolean | New value of the setting (only for the setter methods).                                                                          |
| `DPO_Param1`, `DPO_Param2`, `DPO_Param3` | nullable string  | Data processing options parameters. We did not find any app setting them during this analysis.                                   |
| `TPL_Error`                              | nullable string  | Error message if measurement failed; blank otherwise.                                                                            |

> **Note:** Fields marked as *nullable* are intentionally left empty in many rows, depending on the type of measurement being performed.  
> Each row corresponds to a specific observation, such as checking whether the SDK is integrated, initialized, or retrieving the value of a particular setting.  
> For example, when measuring a setting value (e.g., via `getAutoLogAppEventsEnabled`), it is not meaningful to record whether the SDK was initialized—this is captured in separate rows using dedicated methods.  
> As such, values that are not relevant for a given measurement are explicitly left blank.

---

## Version History
* **2025-05-13 — v1.0**  Initial public release.

---

## Acknowledgements
The work of José M. del Álamo was partially supported by the CEDAR project, funded by the Horizon Europe research program (2021–2027) under grant agreement no. 101135577, and the work of David Rodríguez was partially supported by the PRESECREL project, funded by the Plan Estatal de Investigación Científica y Técnica y de Innovación 2017–2020 (Ministerio de Ciencia e Innovación, Spain – MCIN/AEI/10.13039/501100011033) under grant agreement PID2021124502OB-C43.
This research has also been partially supported by the U.S. National Science Foundation under its Secure and Trustworthy Computing (SaTC) Program (CNS-1914486).
The authors would like to thank U.S. Federal Trade Commission staff for feedback regarding this research.
We also thank the Usable Privacy Policy Project for hosting and disseminating this dataset.