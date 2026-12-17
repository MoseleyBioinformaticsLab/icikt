library(ICIKendallTau)

version <- as.character(packageVersion("ICIKendallTau"))
stopifnot(version == "1.2.21")

x <- 1:10
y <- 10:1
x[c(2, 8)] <- NA
y[2] <- NA
y[4] <- y[5]

samples <- cbind(
  a = c(NA, NA, 1, 1, 2, 4),
  b = c(NA, 3, 1, 1, 2, 4),
  c = NA_real_
)

vectors <- list(x = x, y = y)
matrices <- list(data = samples)
for (perspective in c("global", "local")) {
  pair <- ici_kt(x, y, perspective = perspective)
  vectors[[perspective]] <- as.list(pair)

  result <- ici_kendalltau(samples, perspective = perspective, diag_good = FALSE)
  matrices[[perspective]] <- result[c("cor", "raw", "pvalue", "taumax", "keep")]
}
matrices$relative <- list(
  scaled = ici_kendalltau(samples),
  unscaled = ici_kendalltau(samples, scale_max = FALSE)
)
for (scaling in names(matrices$relative)) {
  matrices$relative[[scaling]] <- matrices$relative[[scaling]][
    c("cor", "raw", "pvalue", "taumax")
  ]
}

mixed <- cbind(
  a = c(NA, 2, 3, 4, 5),
  b = c(1, 0, 3, 4, 5),
  c = c(4, 5, 3, 1, NA)
)
censor <- test_left_censorship(mixed)
censoring <- list(
  data = mixed,
  counts = censor$values,
  pvalue = censor$binomial_test$p.value
)

alternatives <- c(
  `two-sided` = "two.sided", less = "less", greater = "greater"
)
p_values <- function(pvalue, x, y) {
  records <- list()
  for (alternative in names(alternatives)) {
    for (continuity in c(FALSE, TRUE)) {
      records[[length(records) + 1]] <- list(
        alternative = alternative,
        continuity = continuity,
        pvalue = pvalue(x, y, alternative = alternatives[[alternative]],
                        continuity = continuity)
      )
    }
  }
  records
}

untied <- list(x = 1:5, y = c(1, 3, 2, 5, 4))
untied$pvalues <- p_values(
  function(...) ici_kt(..., perspective = "local")[["pvalue"]],
  untied$x, untied$y
)

# ici_kt() understates the variance for tie groups of three or more in both
# samples, so base R provides the reference for this case.
tied <- list(
  x = c(1, 1, 1, 2, 3, 3, 3, 4, 5, 6),
  y = c(5, 6, 6, 6, 4, 3, 3, 3, 1, 2)
)
tied$pvalues <- p_values(
  function(...) cor.test(..., method = "kendall", exact = FALSE)$p.value,
  tied$x, tied$y
)

jsonlite::write_json(
  list(
    version = version,
    vectors = vectors,
    matrices = matrices,
    censoring = censoring,
    inference = list(untied = untied, tied = tied)
  ),
  "test/fixtures/icikendalltau.json",
  auto_unbox = TRUE, na = "null", digits = NA, pretty = TRUE
)
