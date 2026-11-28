# The reference implementations for scripts/averaging_frameworks.py: lme4 + lmerTest (REML, Satterthwaite), pbkrtest
# (Kenward-Roger), clubSandwich (CR2 with Satterthwaite) on the datasets the script writes.
#   Rscript scripts/averaging_frameworks_check.R DIR
suppressMessages({library(lme4); library(lmerTest); library(pbkrtest); library(clubSandwich); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
mine <- fromJSON(file.path(dir, "mine.json"))
out <- list()
for (k in seq_len(nrow(mine))) {
  i <- mine$id[k]
  d <- read.csv(file.path(dir, sprintf("ds%02d.csv", i)))
  # the subset level only where some benchmark has two subsets (otherwise it is not identified: two levels)
  nested <- any(tapply(d$sub, d$bench, function(x) length(unique(x))) > 1)
  form <- if (nested) y ~ 1 + (1 | bench) + (1 | sub) else y ~ 1 + (1 | bench)
  fit <- lmerTest::lmer(form, data = d, REML = TRUE,
                        control = lmerControl(check.nobs.vs.nlev = "ignore", check.nobs.vs.nRE = "ignore"))
  co <- summary(fit, ddf = "Satterthwaite")$coefficients
  res <- list(id = i, mu = unname(co[1, "Estimate"]), se = unname(co[1, "Std. Error"]), df = unname(co[1, "df"]),
              theta = unname(getME(fit, "theta")[c("sub:(Intercept)", "bench:(Intercept)")]), sigma = sigma(fit))
  # lme4 names the factors by grouping; keep (bench, sub) order
  th <- getME(fit, "theta"); res$theta <- unname(c(th[grep("^bench", names(th))], if (nested) th[grep("^sub", names(th))] else 0))
  if (isTRUE(mine$kr[k])) {
    V <- vcovAdj(fit)
    res$se_kr <- sqrt(V[1, 1]); res$df_kr <- get_Lb_ddf(fit, matrix(1, 1, 1))
  }
  ols <- lm(y ~ 1, data = d, weights = w)
  ct <- coef_test(ols, vcov = "CR2", cluster = d$bench, test = "Satterthwaite")
  res$b2_est <- unname(coef(ols)[1]); res$b2_se <- ct$SE[1]; res$b2_df <- ct$df_Satt[1]
  out[[k]] <- res
  cat("dataset", i, "done\n")
}
write_json(out, file.path(dir, "ref.json"), auto_unbox = TRUE, digits = NA)
