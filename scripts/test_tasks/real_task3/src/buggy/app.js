/**
 * Product Listing Application
 *
 * This module handles product data and sorting functionality.
 * BUG: The sortByPrice function sorts in wrong order (high to low instead of low to high)
 */

const products = [
    { id: 1, name: "Wireless Mouse", price: 29.99, rating: 4.5 },
    { id: 2, name: "Mechanical Keyboard", price: 89.99, rating: 4.8 },
    { id: 3, name: "USB-C Hub", price: 45.00, rating: 4.2 },
    { id: 4, name: "Monitor Stand", price: 34.99, rating: 4.0 },
    { id: 5, name: "Webcam HD", price: 59.99, rating: 4.6 },
];

/**
 * Sort products by price (should be low to high)
 * BUG: Currently sorts high to low due to wrong comparison
 */
function sortByPrice(items) {
    return [...items].sort((a, b) => b.price - a.price);  // BUG: should be a.price - b.price
}

/**
 * Format price as currency
 */
function formatPrice(price) {
    return `$${price.toFixed(2)}`;
}

/**
 * Render a single product card
 */
function renderProduct(product, index) {
    return `
        <div class="product-card">
            <div class="product-rank">#${index + 1}</div>
            <div class="product-info">
                <h3 class="product-name">${product.name}</h3>
                <div class="product-price">${formatPrice(product.price)}</div>
                <div class="product-rating">★ ${product.rating}</div>
            </div>
        </div>
    `;
}

/**
 * Render the product list
 */
function renderProductList() {
    const container = document.getElementById('product-list');
    const sortedProducts = sortByPrice(products);

    container.innerHTML = sortedProducts
        .map((product, index) => renderProduct(product, index))
        .join('');

    // Show the first (should be cheapest) product
    const firstProduct = sortedProducts[0];
    document.getElementById('status').innerHTML = `
        <strong>Best Deal:</strong> ${firstProduct.name} at ${formatPrice(firstProduct.price)}
    `;
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', renderProductList);
