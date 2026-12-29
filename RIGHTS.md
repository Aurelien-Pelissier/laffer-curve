# Rights and attribution

Beyond the Laffer Curve: How Governments Shape Their Fiscal Capacity  
Aurélien Pélissier · Public replication package 1.1.1 · Review dated 29 December 2026

The [file register](docs/rights.csv) lists all 38 input files with the source, terms or evidence, distribution decision, retrieval address and SHA-256 digest. The [indicator register](docs/indicators.csv) gives the individual World Bank series credits and licence metadata. Retain these notices and the applicable credits when sharing material. No provider endorses the analysis. The links point to the controlling terms. This review records the basis for this release and does not give new permissions for underlying works.

## What the archive contains

The project's Python code is distributed under the [MIT licence](LICENSE-code.txt) declared in pyproject.toml. That licence applies only to original project code. The paper, figures, estimates and other research outputs remain subject to their authors' rights. Cite the author, title, version and repository record when using this research. No single Creative Commons licence covers the ZIP.

The 27 included inputs are frozen copies of the files used in estimation. Some are extracts from APIs. The project selected series, years and countries, combined and reshaped observations and standardized field names. In particular, two World Bank extracts were reconstructed for the variables used. Analysis code harmonizes country codes and units, combines series and computes transformed measures, projections and model estimates. These are the author's calculations. See [replication notes](docs/replication.md).

| Included files | Conditions and credits |
|---|---|
| 16 OECD extracts | OECD Data Explorer. See the per-file OECD citations and series links in the register. The access date refers to the metadata check. [Section 3 of the OECD terms](https://www.oecd.org/en/about/terms-conditions.html) permits sharing with credit, subject to any dataset-specific restrictions. No additional restriction was identified in the reviewed dataflow metadata. Require attribution in any sublicence and require every subsequent licensee to pass this obligation on. |
| 6 World Bank extracts | World Bank, World Development Indicators and Worldwide Governance Indicators, with the individual providers credited in the indicator register. All 34 distinct series have [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) metadata. The [World Bank dataset terms](https://www.worldbank.org/ext/en/legal/terms-conditions/datasets), including the additional dispute resolution provisions, apply and are incorporated by reference. Require credit to the Bank and listed providers and pass this requirement through all subsequent sublicences. |
| 1 Penn World Table file | [Penn World Table 11.0](https://doi.org/10.34894/FABVLR), [Groningen Growth and Development Centre](https://www.rug.nl/ggdc/productivity/pwt/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Feenstra, Robert C., Robert Inklaar and Marcel P. Timmer (2015), “The Next Generation of the Penn World Table”, American Economic Review 105(10), 3150–3182, www.ggdc.net/pwt. |
| 2 IMF DataMapper extracts | International Monetary Fund, [DataMapper](https://www.imf.org/external/datamapper/), Public Finances in Modern History and [World Economic Outlook](https://www.imf.org/en/Publications/WEO/weo-database). See the IMF notice below. |
| 2 IMF forecast workbooks | Noureddine Echcharfi (2026), Mendeley Data, [IMF WEO Macroeconomic Forecasts Panel Dataset, v11](https://data.mendeley.com/datasets/8dt6xpp6x4/11) and [Extended IMF WEO Macroeconomic Forecasts and Real Time Outturns Panel Dataset, v1](https://data.mendeley.com/datasets/259h4x738v/1). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers the contributor's work. The underlying International Monetary Fund, World Economic Outlook data retain the IMF terms. |

For CC BY material, include the relevant credits, source and licence links, preserve notices, identify modifications and retain prior change notices. Do not impose additional legal or technological restrictions on that material.

### IMF notice

Follow the [IMF Special Terms for Statistical Data](https://www.imf.org/en/About/copyright-and-terms). Preserve accuracy, cite the IMF and database with a link, disclose material transformations and communicate these terms to downstream users. IMF statistics are supplied as is without warranties. For potential commercial reuse request permission from copyright@imf.org. Anyone selling standalone IMF data must tell purchasers that the IMF provides the data free of charge. The statistical terms do not automatically cover report text.

## Files obtained separately

The 11 required external files are listed individually in the register. An external designation means the review did not establish sufficient permission for this archive to rehost the entire file. Access, citation instructions or an open licence on a mirror's code may leave third-party rights unresolved.

- The [Harvard Dataverse deposit](https://doi.org/10.7910/DVN/J104NQ) has a CC0 record. Its five files include third-party fiscal plan material from [Alesina, Favero and Giavazzi](https://igier.unibocconi.eu/research/datasets/fiscal-adjustment-plans/dataset). Only the workbook is required.
- The US series mirrored by [econdata](https://github.com/kvasilopoulos/econdata), the [political stability](https://github.com/heimbergecon/conspolitical) and [European fiscal policy](https://github.com/heimbergecon/fiscalmacroEU) data, and two [tax rate datasets](https://www.guillermovuletin.com/datasets) are retrieved from their respective sources.
- The [Tax Foundation notice](https://taxfoundation.org/copyright-notice/) discusses noncommercial reuse. The [composite dataset](https://github.com/TaxFoundation/worldwide-corporate-tax-rates) is left at source given the uncertain scope of that grant.
- IMF working paper WP/24/210 appendix tables, the Global Fiscal Actions database with report excerpts are left at source because the files include publication material.

The three panels and four event or audit tables are rebuilt locally. Their [hashes](docs/regenerated.csv) are supplied. Four additional [row collections](docs/omitted-rows.json) in the result JSON files are represented by counts. Do not assume the right to publish a restored working directory. Follow each provider's terms before downloading or sharing material.
