# Contributing to Become Advanced at CUDA

Thank you for your interest in contributing! This project aims to be a comprehensive learning resource for CUDA development.

## How to Contribute

### Types of Contributions

We welcome several types of contributions:

1. **New Examples**
   - Implement new CUDA examples demonstrating specific concepts
   - Add optimized versions of existing algorithms
   - Create domain-specific examples (image processing, ML, etc.)

2. **Documentation**
   - Improve existing documentation
   - Add tutorials or guides
   - Fix typos or clarify explanations
   - Translate documentation

3. **Bug Fixes**
   - Fix errors in example code
   - Correct build issues
   - Update deprecated CUDA API calls

4. **Performance Improvements**
   - Optimize existing examples
   - Add profiling results
   - Document optimization techniques

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/become-advanced-at-cuda.git`
3. Create a new branch: `git checkout -b feature/your-feature-name`
4. Make your changes
5. Test your changes
6. Commit and push to your fork
7. Create a Pull Request

## Code Guidelines

### CUDA Code Style

- Use clear, descriptive variable names
- Add comments explaining complex kernels
- Include error checking with CUDA_CHECK macro
- Document kernel parameters and behavior

Example:
```cuda
/**
 * Vector addition kernel
 * @param a First input vector
 * @param b Second input vector
 * @param c Output vector (a + b)
 * @param n Number of elements
 */
__global__ void vectorAdd(const float *a, const float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

### File Organization

For new examples:
- Place in `examples/` directory
- Use descriptive filename: `XX_descriptive_name.cu`
- Number examples sequentially by difficulty
- Include a header comment describing the example

For documentation:
- Place in `docs/` directory
- Use markdown format
- Include table of contents for long documents
- Add code examples where relevant

### Testing Your Changes

Before submitting:

1. **Build test**: Ensure code compiles without warnings
   ```bash
   make clean && make
   ```

2. **Run test**: Verify the example runs correctly
   ```bash
   make run
   ```

3. **Documentation test**: Check markdown rendering
   - Preview locally or use a markdown viewer

4. **Code review**: Review your own changes
   - Remove debugging code
   - Check for hardcoded values
   - Ensure comments are clear

## Example Checklist

When adding a new CUDA example:

- [ ] Code compiles without warnings
- [ ] Includes comprehensive comments
- [ ] Uses error checking (CUDA_CHECK)
- [ ] Validates results
- [ ] Follows naming conventions
- [ ] Header comment explains the example
- [ ] Performance considerations documented
- [ ] Tested on at least one GPU (mention in PR)
- [ ] Added to build system (Makefile/CMakeLists.txt)
- [ ] README updated if necessary

## Documentation Checklist

When adding or updating documentation:

- [ ] Markdown syntax is correct
- [ ] Code examples are tested
- [ ] Links are valid
- [ ] Spelling and grammar checked
- [ ] Consistent with existing documentation style
- [ ] Added to README if it's a new doc file

## Pull Request Process

1. **Title**: Use clear, descriptive title
   - Good: "Add convolution example with shared memory"
   - Bad: "Update files"

2. **Description**: Explain what and why
   - What does this PR add/fix?
   - Why is this change needed?
   - Any performance improvements?
   - Testing performed?

3. **Small PRs**: Keep changes focused
   - One feature/fix per PR
   - Easier to review and merge

4. **Respond to feedback**: Address review comments
   - Be open to suggestions
   - Explain your reasoning if you disagree

## Example PR Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] New example
- [ ] Documentation
- [ ] Bug fix
- [ ] Performance improvement

## Testing
- Tested on: [GPU model]
- CUDA version: [version]
- Results: [brief summary]

## Checklist
- [ ] Code compiles without warnings
- [ ] Example runs correctly
- [ ] Documentation updated
- [ ] Follows style guidelines
```

## Code of Conduct

- Be respectful and constructive
- Welcome newcomers and help them learn
- Focus on the code, not the person
- Assume good intentions

## Questions?

- Open an issue for discussion
- Check existing issues and PRs first
- Be specific about your question

## Recognition

Contributors will be acknowledged in:
- Git commit history
- README contributors section (future)
- Release notes (for significant contributions)

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (see LICENSE file).

---

Thank you for helping make this project better! 🚀
