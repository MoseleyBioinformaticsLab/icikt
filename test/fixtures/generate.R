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
  vectors[[perspective]] <- as.list(pair[c("tau", "pvalue", "tau_max")])

  result <- ici_kendalltau(samples, perspective = perspective, diag_good = FALSE)
  matrices[[perspective]] <- result[c("cor", "raw", "pvalue", "taumax", "keep")]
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

jsonlite::write_json(
  list(
    version = version,
    vectors = vectors,
    matrices = matrices,
    censoring = censoring
  ),
  "test/fixtures/icikendalltau.json",
  auto_unbox = TRUE, na = "null", digits = NA, pretty = TRUE
)
