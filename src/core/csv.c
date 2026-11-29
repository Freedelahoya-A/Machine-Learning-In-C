#include "csv.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CSV_LINE_MAX 16384
#define MAX_COLS     512
#define MAX_CATS     64
#define MAX_NAME_LEN 64

typedef struct {
    char name[MAX_NAME_LEN];
    bool is_cat;
    size_t cat_count;
    char cats[MAX_CATS][MAX_NAME_LEN];
    size_t feat_offset;
} ColSchema;

static bool is_blank_line(const char *s) {
    while (*s) {
        if (!isspace((unsigned char)*s)) return false;
        s++;
    }
    return true;
}

static char *trim(char *s) {
    while (*s && (isspace((unsigned char)*s) || *s == '"')) s++;
    size_t len = strlen(s);
    while (len > 0 && (isspace((unsigned char)s[len - 1]) || s[len - 1] == '"')) {
        s[--len] = '\0';
    }
    return s;
}

static size_t split_line(char *line, char delim, char **tokens, size_t max_tokens) {
    size_t count = 0;
    char *p = line;
    while (count < max_tokens) {
        tokens[count++] = p;
        char *sep = strchr(p, delim);
        if (!sep) break;
        *sep = '\0';
        p = sep + 1;
    }
    for (size_t i = 0; i < count; i++) {
        tokens[i] = trim(tokens[i]);
    }
    return count;
}

static bool parse_float_exact(const char *s, float *out) {
    if (*s == '\0') return false;
    char *end = NULL;
    float v = strtof(s, &end);
    if (end == s || *end != '\0') return false;
    if (out) *out = v;
    return true;
}

static int find_or_add_cat(ColSchema *col, const char *val, bool allow_add) {
    for (size_t i = 0; i < col->cat_count; i++) {
        if (strcmp(col->cats[i], val) == 0) return (int)i;
    }
    if (!allow_add || col->cat_count >= MAX_CATS) return -1;
    snprintf(col->cats[col->cat_count], MAX_NAME_LEN, "%s", val);
    return (int)(col->cat_count++);
}

Dataset csv_load(const char *path, bool has_header, int target_col) {
    Dataset ds = {0};
    FILE *fp = fopen(path, "r");
    if (!fp) {
        perror("csv_load fopen failed");
        return ds;
    }

    char line[CSV_LINE_MAX];
    char *tokens[MAX_COLS];
    char delim = ',';
    size_t total_cols = 0;

    // Detect delimiter & header from first non-blank line
    while (fgets(line, sizeof(line), fp)) {
        if (is_blank_line(line)) continue;
        delim = strchr(line, ',') ? ',' : (strchr(line, '\t') ? '\t' : ',');
        total_cols = split_line(line, delim, tokens, MAX_COLS);
        break;
    }

    if (total_cols < 2) {
        fprintf(stderr, "CSV error: expected at least 2 columns\n");
        fclose(fp);
        return ds;
    }

    size_t tcol = (target_col < 0) ? (total_cols - 1) : (size_t)target_col;
    if (tcol >= total_cols) {
        fprintf(stderr, "CSV error: target_col %zu out of range (0..%zu)\n",
                tcol, total_cols - 1);
        fclose(fp);
        return ds;
    }

    ColSchema *schema = calloc(total_cols, sizeof(ColSchema));
    for (size_t c = 0; c < total_cols; c++) {
        if (has_header) {
            snprintf(schema[c].name, MAX_NAME_LEN, "%s", tokens[c]);
        } else {
            snprintf(schema[c].name, MAX_NAME_LEN, "col_%zu", c);
        }
    }

    // Pass 1: count valid rows and discover categorical columns + unique values
    if (!has_header) rewind(fp);
    size_t rows = 0;

    while (fgets(line, sizeof(line), fp)) {
        if (is_blank_line(line)) continue;
        size_t n = split_line(line, delim, tokens, MAX_COLS);
        if (n != total_cols) continue; // Skip truncated/malformed rows safely

        float dummy;
        if (!parse_float_exact(tokens[tcol], &dummy)) continue;

        for (size_t c = 0; c < total_cols; c++) {
            if (c == tcol) continue;
            if (!schema[c].is_cat) {
                if (!parse_float_exact(tokens[c], NULL)) {
                    schema[c].is_cat = true;
                    find_or_add_cat(&schema[c], tokens[c], true);
                }
            } else {
                find_or_add_cat(&schema[c], tokens[c], true);
            }
        }
        rows++;
    }

    if (rows == 0) {
        fprintf(stderr, "CSV error: no valid data rows found\n");
        free(schema);
        fclose(fp);
        return ds;
    }

    // Compute expanded feature count (1 for numeric, K-1 for K-category one-hot)
    size_t num_features = 0;
    for (size_t c = 0; c < total_cols; c++) {
        if (c == tcol) continue;
        schema[c].feat_offset = num_features;
        if (!schema[c].is_cat) {
            num_features += 1;
        } else if (schema[c].cat_count > 1) {
            num_features += (schema[c].cat_count - 1);
        }
    }

    ds.rows = rows;
    ds.features = num_features;
    ds.X = mat_alloc(ds.rows, ds.features);
    ds.y = mat_alloc(ds.rows, 1);
    ds.feature_names = calloc(ds.features, sizeof(char *));

    for (size_t c = 0; c < total_cols; c++) {
        if (c == tcol) continue;
        if (!schema[c].is_cat) {
            ds.feature_names[schema[c].feat_offset] = calloc(MAX_NAME_LEN * 2, 1);
            snprintf(ds.feature_names[schema[c].feat_offset], MAX_NAME_LEN * 2,
                     "%s", schema[c].name);
        } else {
            for (size_t k = 1; k < schema[c].cat_count; k++) {
                size_t idx = schema[c].feat_offset + (k - 1);
                ds.feature_names[idx] = calloc(MAX_NAME_LEN * 2, 1);
                snprintf(ds.feature_names[idx], MAX_NAME_LEN * 2,
                         "%s=%s", schema[c].name, schema[c].cats[k]);
            }
        }
    }

    // Pass 2: populate X and y
    rewind(fp);
    bool skipped_header = !has_header;
    size_t r = 0;

    while (fgets(line, sizeof(line), fp) && r < ds.rows) {
        if (is_blank_line(line)) continue;
        if (!skipped_header) {
            skipped_header = true;
            continue;
        }
        size_t n = split_line(line, delim, tokens, MAX_COLS);
        if (n != total_cols) continue;

        float target_val = 0.0f;
        if (!parse_float_exact(tokens[tcol], &target_val)) continue;
        MAT_AT(ds.y, r, 0) = target_val;

        for (size_t c = 0; c < total_cols; c++) {
            if (c == tcol) continue;
            if (!schema[c].is_cat) {
                float v = 0.0f;
                parse_float_exact(tokens[c], &v);
                MAT_AT(ds.X, r, schema[c].feat_offset) = v;
            } else if (schema[c].cat_count > 1) {
                int idx = find_or_add_cat(&schema[c], tokens[c], false);
                if (idx > 0) {
                    MAT_AT(ds.X, r, schema[c].feat_offset + (size_t)(idx - 1)) = 1.0f;
                }
            }
        }
        r++;
    }

    free(schema);
    fclose(fp);
    ds.ok = true;
    return ds;
}

void dataset_free(Dataset *ds) {
    if (ds->feature_names) {
        for (size_t i = 0; i < ds->features; i++) {
            free(ds->feature_names[i]);
        }
        free(ds->feature_names);
        ds->feature_names = NULL;
    }
    mat_free(&ds->X);
    mat_free(&ds->y);
    ds->rows = 0;
    ds->features = 0;
    ds->ok = false;
}