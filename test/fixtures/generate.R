library(ICIKendallTau)

version <- as.character(packageVersion("ICIKendallTau"))
stopifnot(version == "1.3.1")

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
statistics <- c("cor", "raw", "pvalue", "taumax", "completeness")
matrices <- list(data = samples)
medians <- rbind(
  c(0, 2, 8, 12),
  c(NA, -1, 5, 10),
  c(NA, 7, NA, 4)
)
matrices$medians <- list(
  data = medians,
  col = calculate_matrix_medians(medians),
  row = calculate_matrix_medians(medians, use = "row"),
  col_rm = calculate_matrix_medians(medians, na.rm = TRUE),
  row_rm = calculate_matrix_medians(medians, use = "row", na.rm = TRUE)
)
centers <- c(-2, 0, NA, 5)
matrices$noise <- list(
  value = centers,
  centered = add_uniform_noise(centers, n_rep = 3, sd = 0),
  zero = add_uniform_noise(centers, n_rep = 3, sd = 0, use_zero = TRUE)
)
rank_data <- cbind(
  a = c(4, 4, 2, 1, 0),
  b = c(0, 2, 0, NA, 6),
  c = c(NA, 0, 1, 2, NA),
  d = c(5, 1, 0, 3, 2)
)
classes <- c("B", "A", "B", "A")
ranked <- rank_order_data(rank_data, sample_classes = classes)
matrices$ranking <- list(
  data = rank_data, labels = colnames(rank_data), classes = classes,
  groups = lapply(ranked, function(group) {
    list(
      original = group$original, ordered = group$ordered,
      n_na = group$n_na_rank$n_na, median_rank = group$n_na_rank$median_rank
    )
  })
)
ordinary <- cbind(
  a = 0:5,
  b = c(1, 3, 2, 4, 5, 6),
  c = c(NA, 2, 3, 1, 5, 6)
)
matrices$ordinary <- list(data = ordinary, labels = colnames(ordinary))
for (use in c("complete.obs", "pairwise.complete.obs")) {
  result <- kt_fast(ordinary, use = use)
  observed <- if (use == "complete.obs") na.omit(ordinary) else ordinary
  matrices$ordinary[[use]] <- list(
    tau = result$tau, pvalue = result$pvalue,
    n_values = crossprod(!is.na(observed))
  )
}
correlations <- cbind(
  a = c(1, 1, 2, 3, 4, 5),
  b = c(NA, 2, 4, 1, 5, 3),
  c = c(0, 1, 2, 5, 3, 4)
)
matrices$correlations <- list(
  data = correlations, labels = colnames(correlations)
)
for (use in c("complete.obs", "pairwise.complete.obs")) {
  for (method in c("pearson", "spearman")) {
    result <- suppressWarnings(cor_fast(
      correlations, use = use, method = method, return_matrix = FALSE
    ))$rho
    matrices$correlations[[use]][[method]] <- as.list(
      result[c("s1", "s2", "rho", "pvalue", "n_values")]
    )
  }
}
asymmetric <- matrix(
  c(1, -0.2, NA, 0.4, 1, 0, 0.6, 0.7, 1), nrow = 3,
  dimnames = list(letters[1:3], letters[1:3])
)
long <- cor_matrix_2_long_df(asymmetric)
triangle <- long[long$s1 < long$s2, ]
matrices$reshape <- list(
  labels = rownames(asymmetric),
  data = asymmetric,
  long = long,
  triangle = triangle,
  square = long_df_2_cor_matrix(triangle),
  independent = long_df_2_cor_matrix(triangle, is_square = FALSE)
)
for (perspective in c("global", "local")) {
  pair <- ici_kt(x, y, perspective = perspective)
  vectors[[perspective]] <- as.list(pair)

  result <- ici_kendalltau(samples, perspective = perspective, diag_good = FALSE)
  matrices[[perspective]] <- result[c(statistics, "keep")]
}
matrices$relative <- list(
  scaled = ici_kendalltau(samples),
  unscaled = ici_kendalltau(samples, scale_max = FALSE)
)
matrices$standalone <- list(
  labels = colnames(samples),
  completeness = pairwise_completeness(samples),
  counts = pairwise_completeness(samples, return_matrix = FALSE)[
    c("s1", "s2", "missingness", "completeness")
  ]
)
for (scaling in names(matrices$relative)) {
  matrices$relative[[scaling]] <- matrices$relative[[scaling]][statistics]
}

# jsonlite writes nonfinite numbers as strings only when asked, and NaN rather
# than NA keeps every encoded value parseable by Python's float().
encode <- function(values) jsonlite::toJSON(values, na = "string", digits = NA)
marked <- cbind(
  a = c(0, -2, 4, 6, Inf, 1),
  b = c(1, 2, 3, 4, 5, -99),
  c = c(-Inf, 0, 2, -99, 3, 5)
)
marker_sets <- list(
  default = c(NaN, Inf, 0),
  custom = c(-Inf, -99),
  none = numeric(0)
)
markers <- list(data = encode(marked), cases = list())
for (name in names(marker_sets)) {
  for (perspective in c("global", "local")) {
    result <- ici_kendalltau(
      marked,
      global_na = marker_sets[[name]], perspective = perspective,
      diag_good = FALSE
    )
    markers$cases[[length(markers$cases) + 1]] <- c(
      list(
        global_na = encode(marker_sets[[name]]),
        perspective = perspective
      ),
      result[c(statistics, "keep")]
    )
  }
}
matrices$markers <- markers

selection <- cbind(a = 1:5, b = 5:1, c = c(1, 1, 2, 2, 3), d = c(2, 3, 3, 4, 4))
include <- c("d", "c", "d")
pairs <- data.frame(first = c("d", "b", "d"), second = c("c", "d", "b"))
explicit <- ici_kendalltau(selection, include_only = pairs)[statistics]
one_to_many <- ici_kendalltau(selection, include_only = list("d", c("b", "c")))
stopifnot(identical(explicit, one_to_many[statistics]))
matrices$selection <- list(
  data = selection,
  labels = colnames(selection),
  include = include,
  result = ici_kendalltau(selection, include_only = include)[statistics],
  pairs = pairs,
  long = ici_kendalltau(selection, include_only = pairs, return_matrix = FALSE)$cor[
    c("s1", "s2", statistics)
  ],
  explicit = explicit
)

# R warns about the constant sample and about having no maximum to scale by.
constant <- cbind(a = c(1, 1, 1), b = c(1, 2, 3), c = c(3, 1, 2))
missing <- matrix(NA_real_, 3, 3, dimnames = list(NULL, colnames(constant)))
matrices$undefined <- suppressWarnings(list(
  data = constant,
  selected = ici_kendalltau(
    constant, include_only = list("a", "b"), diag_good = FALSE
  )[statistics],
  missing = ici_kendalltau(missing)[statistics]
))

mixed <- cbind(
  a = c(NA, 2, 3, 4, 5),
  b = c(1, 0, 3, 4, 5),
  c = c(4, 5, 3, 1, NA)
)
censor <- test_left_censorship(mixed)
censoring <- list(mixed = list(
  data = mixed,
  counts = censor$values,
  pvalue = censor$binomial_test$p.value
))

# Class x has a sample without observed values and a wholly missing row,
# class y is complete, and the singleton class z has no eligible trials.
grouped <- cbind(
  a = c(1, 0, 3, NA, 5, 2),
  b = c(2, 4, NA, NA, 1, 6),
  c = c(NA, NA, NA, NA, NA, NA),
  d = c(5, 3, 4, 2, 1, 6),
  e = c(1, 2, 3, 4, 5, 6),
  f = c(3, NA, 1, 2, 6, 5)
)
classes <- c("x", "x", "x", "y", "y", "z")
censor <- test_left_censorship(grouped, sample_classes = classes)
censoring$classes <- list(
  data = grouped,
  classes = classes,
  counts = censor$values,
  pvalue = censor$binomial_test$p.value
)
complete <- cbind(a = c(1, 2, 3), b = c(3, 1, 2))
censoring$complete <- list(
  data = complete,
  null = is.null(suppressMessages(test_left_censorship(complete)))
)
absent <- rbind(absent = c(NA, NA), complete = c(1, 2))
censoring$zero_trials <- list(
  data = absent,
  error = tryCatch(test_left_censorship(absent), error = conditionMessage)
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
        z_score = unname(cor.test(x, y, method = "kendall", exact = FALSE,
                                  continuity = continuity)$statistic),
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
stopifnot(isTRUE(all.equal(untied$pvalues, p_values(
  function(...) cor.test(..., method = "kendall", exact = FALSE)$p.value,
  untied$x, untied$y
))))
stopifnot(isTRUE(all.equal(untied$pvalues, p_values(
  function(...) kt_fast(...)$pvalue[1, 2],
  untied$x, untied$y
))))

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
  auto_unbox = TRUE, na = "null", digits = NA, pretty = TRUE,
  json_verbatim = TRUE
)
