# The reference for scripts/averaging_rates_check.py: R survey's svyciprop ("beta", Korn and Graubard; "logit") and
# svymean's standard error on the datasets the script writes (strata as srbf collapses them, problem weights w_b / n_b).
#   Rscript scripts/averaging_rates_check.R DIR
suppressMessages({library(survey); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
mine <- fromJSON(file.path(dir, "mine.json"))
out <- list()
for (k in seq_len(nrow(mine))) {
  i <- mine$id[k]
  d <- read.csv(file.path(dir, sprintf("ds%02d.csv", i)))
  des <- svydesign(ids = ~1, strata = ~stratum, weights = ~pw, data = d)
  m <- svymean(~y, des)
  b <- svyciprop(~y, des, method = "beta")
  l <- suppressWarnings(svyciprop(~y, des, method = "logit"))
  out[[k]] <- list(id = i, p = unname(coef(m)[1]), se = unname(sqrt(vcov(m)[1, 1])),
                   beta = unname(as.numeric(attr(b, "ci"))), logit = unname(as.numeric(attr(l, "ci"))))
  cat("dataset", i, "done\n")
}
write_json(out, file.path(dir, "ref.json"), auto_unbox = TRUE, digits = NA)
