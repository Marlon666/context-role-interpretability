"""Resume completed stages without retraining or selecting from confirmation data."""
import train_models, diagnostics, validate_results

if __name__=='__main__':
    train_models.main()
    diagnostics.main()
    validate_results.main()
    import make_report
    make_report.main()
